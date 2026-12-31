//! Claude Code executor — a development backend that runs generation through
//! the local `claude` CLI, on whatever account that CLI is logged in to.
//!
//! Every call is one `claude -p` process: prompt on stdin, JSON events on
//! stdout. Tools, MCP servers, settings files and CLAUDE.md are all switched
//! off, so the model sees the engine's prompt plus the CLI's own short preamble
//! and nothing from the user's setup.
//!
//! Only generation moves. Embeddings and reranking have no Claude Code
//! equivalent and stay on their own clients.

use std::path::PathBuf;
use std::process::Stdio;
use std::time::Duration;

use async_trait::async_trait;
use serde::Deserialize;
use tokio::io::AsyncWriteExt;
use tokio::process::Command;
use tokio::sync::Semaphore;

use base::error::AlzinaError;
use base::identity::AgentId;
use base::AlzinaResult;
use orchestration::AgentExecutor;

/// Ceiling on one call. A timed-out child is killed, not left running.
const CALL_TIMEOUT: Duration = Duration::from_secs(900);
/// Each call is a separate process, so cap how many run at once.
const MAX_CONCURRENT: usize = 8;
const MAX_ATTEMPTS: u32 = 3;
const BACKOFF_BASE: Duration = Duration::from_secs(2);
/// Stage 1 rewrites a whole graph in one reply; leave room for it.
const MAX_OUTPUT_TOKENS: &str = "64000";
/// Pinned so the user's own effort setting cannot change a run.
const EFFORT: &str = "medium";
const DEFAULT_SYSTEM: &str =
    "Follow the instructions in the user message. Reply with the requested output only.";

/// Runs generation through the `claude` CLI.
pub struct ClaudeCodeExecutor {
    program: PathBuf,
    permits: Semaphore,
    timeout: Duration,
    backoff_base: Duration,
}

/// Why one attempt failed, and whether another could succeed.
struct Failure {
    message: String,
    retry: bool,
    /// The login or the plan was refused, so no other call can succeed either.
    account: bool,
}

impl Failure {
    fn retry(message: impl Into<String>) -> Self {
        Self { message: message.into(), retry: true, account: false }
    }
    fn fatal(message: impl Into<String>) -> Self {
        Self { message: message.into(), retry: false, account: false }
    }
    fn account(message: impl Into<String>) -> Self {
        Self { message: message.into(), retry: false, account: true }
    }
}

impl ClaudeCodeExecutor {
    /// Use the `claude` binary found on `PATH`.
    pub fn new() -> Self {
        Self::with_program("claude", CALL_TIMEOUT, BACKOFF_BASE)
    }

    fn with_program(program: impl Into<PathBuf>, timeout: Duration, backoff_base: Duration) -> Self {
        Self {
            program: program.into(),
            permits: Semaphore::new(MAX_CONCURRENT),
            timeout,
            backoff_base,
        }
    }

    async fn call(&self, system: &str, prompt: &str, model: &str, task: &str) -> AlzinaResult<String> {
        let err = |m: String| AlzinaError::Orchestration(format!("Claude Code {task}: {m}"));
        let model = cli_model(model).map_err(err)?;
        let _permit = self.permits.acquire().await.map_err(|e| err(e.to_string()))?;

        let mut attempt = 1;
        loop {
            match self.attempt(system, prompt, &model, task).await {
                Ok(text) => return Ok(text),
                Err(f) if f.retry && attempt < MAX_ATTEMPTS => {
                    tracing::warn!(task, attempt, error = %f.message, "Claude Code call failed; retrying");
                    tokio::time::sleep(self.backoff_base * 2u32.pow(attempt - 1)).await;
                    attempt += 1;
                }
                Err(f) if f.account => {
                    return Err(AlzinaError::AccountRejected(format!("Claude Code {task}: {}", f.message)));
                }
                Err(f) => return Err(err(format!("{} (attempt {attempt})", f.message))),
            }
        }
    }

    async fn attempt(&self, system: &str, prompt: &str, model: &str, task: &str) -> Result<String, Failure> {
        // At its start the CLI lists every file under its folder. In the shared temp
        // folder that took 14 seconds of processor time for each call, and 0.4 here.
        let folder = tempfile::tempdir()
            .map_err(|e| Failure::fatal(format!("cannot make a folder for the call: {e}")))?;
        let mut cmd = Command::new(&self.program);
        cmd.args(["-p", "--safe-mode", "--strict-mcp-config", "--no-session-persistence"])
            .args(["--setting-sources", "", "--tools", ""])
            // The event stream, not the lone result object: only the events
            // carry the error codes that `account_refused` reads.
            .args(["--output-format", "stream-json", "--verbose", "--effort", EFFORT])
            .args(["--model", model, "--system-prompt", system])
            .current_dir(folder.path())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        for (name, _) in std::env::vars_os() {
            if name.to_str().is_some_and(is_stripped_env) {
                cmd.env_remove(&name);
            }
        }
        cmd.env("CLAUDE_CODE_MAX_OUTPUT_TOKENS", MAX_OUTPUT_TOKENS);

        let mut child = cmd
            .spawn()
            .map_err(|e| Failure::fatal(format!("cannot start `{}`: {e}", self.program.display())))?;
        let mut stdin = child.stdin.take().expect("stdin is piped");
        let run = async {
            // Write and read together: a large prompt would otherwise block on
            // a full pipe. A write error means the child exited early, and its
            // own output says why.
            let write = async {
                let _ = stdin.write_all(prompt.as_bytes()).await;
                drop(stdin);
            };
            tokio::join!(write, child.wait_with_output()).1
        };
        let output = tokio::time::timeout(self.timeout, run)
            .await
            .map_err(|_| Failure::fatal(format!("timed out after {}s", self.timeout.as_secs())))?
            .map_err(|e| Failure::retry(format!("reading output: {e}")))?;

        let stdout = String::from_utf8_lossy(&output.stdout);
        let Some(reply) = parse_reply(&stdout) else {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(Failure::retry(format!(
                "no JSON result ({}): {}",
                output.status,
                snippet(if stderr.trim().is_empty() { &stdout } else { &stderr })
            )));
        };
        let failed = reply.is_error || !output.status.success();
        let account = failed && account_refused(&reply);
        let usage = reply.usage.unwrap_or_default();
        tracing::info!(
            target: "ttd_perf",
            task,
            model,
            input_tokens = usage.input_tokens + usage.cache_creation_input_tokens + usage.cache_read_input_tokens,
            output_tokens = usage.output_tokens,
            list_cost_usd = reply.total_cost_usd.unwrap_or(0.0),
            duration_ms = reply.duration_ms.unwrap_or(0),
            stop_reason = reply.stop_reason.as_deref().unwrap_or(""),
            "ttd_perf: claude code call"
        );
        if account {
            let text = snippet(reply.result.as_deref().unwrap_or_default());
            return Err(Failure::account(format!("CLI error: {text}")));
        }
        check_reply(failed, reply.stop_reason.as_deref(), reply.result)
    }
}

impl Default for ClaudeCodeExecutor {
    fn default() -> Self {
        Self::new()
    }
}

/// Whether a failed reply means that the login or the plan was refused.
///
/// The CLI names the cause in the `error` code of its last assistant event. A
/// `rate_limit` code can be a short server throttle or a used-up plan; only the
/// plan's own limit comes with a `rejected` rate-limit event. When neither
/// settles it, fall back on the messages the CLI documents, matched from the
/// start: the throttle message also contains the words "usage limit".
fn account_refused(reply: &Reply) -> bool {
    if matches!(reply.api_error_status, Some(401 | 402)) {
        return true;
    }
    match reply.error_code.as_deref() {
        Some("authentication_failed" | "oauth_org_not_allowed" | "account_on_hold" | "billing_error") => true,
        Some("rate_limit") if reply.plan_limit_rejected => true,
        Some("rate_limit") | None => {
            let text = reply.result.as_deref().unwrap_or_default().trim_start();
            ["You've hit your ", "Claude AI usage limit reached", "Not logged in", "Invalid API key", "Credit balance "]
                .iter()
                .any(|start| text.starts_with(start))
        }
        Some(_) => false,
    }
}

/// Decide whether a parsed reply is an answer. On failure the CLI puts its
/// error message in `result`, so an error must never pass through as text.
fn check_reply(failed: bool, stop_reason: Option<&str>, result: Option<String>) -> Result<String, Failure> {
    let text = result.unwrap_or_default();
    if stop_reason == Some("refusal") {
        return Err(Failure::fatal(format!("model refused: {}", snippet(&text))));
    }
    if failed {
        return Err(Failure::retry(format!("CLI error: {}", snippet(&text))));
    }
    if stop_reason == Some("max_tokens") {
        return Err(Failure::fatal("reply was cut off at the output token limit"));
    }
    if text.trim().is_empty() {
        return Err(Failure::retry("empty reply"));
    }
    Ok(text)
}

/// Map an OpenRouter-shaped slug to the CLI's model id:
/// `anthropic/claude-haiku-5.5` → `claude-haiku-5-5`.
fn cli_model(slug: &str) -> Result<String, String> {
    let bare = slug.strip_prefix("anthropic/").unwrap_or(slug);
    if !bare.starts_with("claude-") {
        return Err(format!("model `{slug}` is not a Claude model; this backend can only run those"));
    }
    Ok(bare.replace('.', "-"))
}

/// Environment the child must not inherit: API keys, which would bill an API
/// account in place of the CLI login, and the state of any Claude Code session
/// this process was started from. The login itself is kept.
fn is_stripped_env(name: &str) -> bool {
    if matches!(name, "CLAUDE_CONFIG_DIR" | "CLAUDE_CODE_OAUTH_TOKEN") {
        return false;
    }
    name.starts_with("ANTHROPIC_") || name.starts_with("CLAUDE")
}

fn snippet(s: &str) -> String {
    s.trim().chars().take(300).collect()
}

#[derive(Deserialize)]
struct Reply {
    #[serde(default)]
    is_error: bool,
    result: Option<String>,
    stop_reason: Option<String>,
    total_cost_usd: Option<f64>,
    duration_ms: Option<u64>,
    usage: Option<Usage>,
    /// HTTP status of the API error that ended the call, if one did.
    api_error_status: Option<u16>,
    /// `error` code of the last assistant event.
    #[serde(skip)]
    error_code: Option<String>,
    /// The last rate-limit event said that the plan's limit refused the call.
    #[serde(skip)]
    plan_limit_rejected: bool,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct Usage {
    input_tokens: u64,
    cache_creation_input_tokens: u64,
    cache_read_input_tokens: u64,
    output_tokens: u64,
}

/// The CLI prints one JSON event per line. The other two shapes it can print, a
/// lone result object and an array of events, are read as well.
fn parse_reply(stdout: &str) -> Option<Reply> {
    let mut events: Vec<serde_json::Value> =
        stdout.lines().filter_map(|line| serde_json::from_str(line).ok()).collect();
    if let [serde_json::Value::Array(inner)] = events.as_mut_slice() {
        events = std::mem::take(inner);
    }
    let last = |kind: &str| events.iter().rev().find(|e| e["type"] == kind);
    let mut reply: Reply = serde_json::from_value(last("result")?.clone()).ok()?;
    reply.error_code = last("assistant").and_then(|e| e["error"].as_str()).map(String::from);
    reply.plan_limit_rejected =
        last("rate_limit_event").is_some_and(|e| e["rate_limit_info"]["status"] == "rejected");
    Some(reply)
}

#[async_trait]
impl AgentExecutor for ClaudeCodeExecutor {
    async fn execute(
        &self,
        _agent_id: &AgentId,
        instruction: &str,
        model: &str,
        task: &str,
    ) -> AlzinaResult<String> {
        self.call(DEFAULT_SYSTEM, instruction, model, task).await
    }

    async fn execute_with_system(
        &self,
        _agent_id: &AgentId,
        system: &str,
        instruction: &str,
        model: &str,
        task: &str,
    ) -> AlzinaResult<String> {
        let system = if system.trim().is_empty() { DEFAULT_SYSTEM } else { system };
        self.call(system, instruction, model, task).await
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    const HAIKU: &str = "anthropic/claude-haiku-5.5";

    /// A stand-in `claude`: logs one line per call, then runs `body`.
    fn fake(body: &str) -> (tempfile::TempDir, ClaudeCodeExecutor) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("claude");
        let log = dir.path().join("calls");
        std::fs::write(&path, format!("#!/bin/sh\necho \"$@\" >> '{}'\n{body}\n", log.display())).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        let exec = ClaudeCodeExecutor::with_program(path, Duration::from_secs(20), Duration::from_millis(1));
        (dir, exec)
    }

    fn calls(dir: &tempfile::TempDir) -> Vec<String> {
        std::fs::read_to_string(dir.path().join("calls"))
            .unwrap_or_default()
            .lines()
            .map(String::from)
            .collect()
    }

    async fn run(exec: &ClaudeCodeExecutor, prompt: &str) -> Result<String, String> {
        exec.execute(&AgentId::new("t"), prompt, HAIKU, "test")
            .await
            .map_err(|e| e.to_string())
    }

    #[tokio::test]
    async fn each_call_runs_in_an_empty_folder_that_goes_away() {
        let (dir, exec) = fake(
            r#"cat >/dev/null; ls -A | wc -l >> "$(dirname "$0")/seen"; pwd >> "$(dirname "$0")/seen"
echo '{"type":"result","is_error":false,"stop_reason":"end_turn","result":"ok"}'"#,
        );
        run(&exec, "p").await.unwrap();
        let seen = std::fs::read_to_string(dir.path().join("seen")).unwrap();
        let (files, folder) = seen.trim().split_once('\n').unwrap();
        assert_eq!(files.trim(), "0");
        assert!(!std::path::Path::new(folder).exists(), "{folder}");
    }

    #[tokio::test]
    async fn returns_the_result_and_isolates_the_call() {
        let (dir, exec) = fake(r#"cat >/dev/null; echo '{"type":"result","is_error":false,"stop_reason":"end_turn","result":"<graph/>"}'"#);
        assert_eq!(run(&exec, "hi").await.unwrap(), "<graph/>");
        let args = &calls(&dir)[0];
        assert!(args.contains("--model claude-haiku-5-5"), "{args}");
        assert!(args.contains("--safe-mode") && args.contains("--strict-mcp-config"), "{args}");
    }

    #[tokio::test]
    async fn a_large_prompt_arrives_whole_on_stdin() {
        let (_dir, exec) = fake(r#"n=$(wc -c | tr -d ' '); echo "{\"type\":\"result\",\"result\":\"$n\"}""#);
        assert_eq!(run(&exec, &"x".repeat(400_000)).await.unwrap(), "400000");
    }

    #[tokio::test]
    async fn an_error_message_is_never_returned_as_an_answer() {
        let (dir, exec) = fake(r#"cat >/dev/null; echo '{"type":"result","is_error":true,"result":"API Error: 529 overloaded"}'; exit 1"#);
        assert!(run(&exec, "hi").await.unwrap_err().contains("529"));
        assert_eq!(calls(&dir).len(), 3, "transient errors retry");
    }

    #[tokio::test]
    async fn usage_limit_and_refusal_do_not_retry() {
        for reply in [
            r#"{"type":"result","is_error":true,"result":"You've hit your usage limit"}"#,
            r#"{"type":"result","is_error":false,"stop_reason":"refusal","result":""}"#,
        ] {
            let (dir, exec) = fake(&format!("cat >/dev/null; cat <<'EOF'\n{reply}\nEOF"));
            assert!(run(&exec, "hi").await.is_err());
            assert_eq!(calls(&dir).len(), 1, "{reply}");
        }
    }

    async fn fails_with(stdout: &str) -> (AlzinaError, usize) {
        let (dir, exec) = fake(&format!("cat >/dev/null; cat <<'EOF'\n{stdout}\nEOF\nexit 1"));
        let err = exec.execute(&AgentId::new("t"), "hi", HAIKU, "test").await.unwrap_err();
        (err, calls(&dir).len())
    }

    /// #11: a missing login or a used-up plan must end the run, so it is typed.
    #[tokio::test]
    async fn a_refused_login_or_plan_is_an_account_rejection() {
        for stdout in [
            // Structured signals, with a message that alone says nothing.
            r#"{"type":"assistant","error":"authentication_failed"}
{"type":"result","is_error":true,"result":"x"}"#,
            r#"{"type":"assistant","error":"billing_error"}
{"type":"result","is_error":true,"result":"x"}"#,
            r#"{"type":"rate_limit_event","rate_limit_info":{"status":"rejected"}}
{"type":"assistant","error":"rate_limit"}
{"type":"result","is_error":true,"api_error_status":429,"result":"x"}"#,
            r#"{"type":"result","is_error":true,"api_error_status":401,"result":"x"}"#,
            // The result object alone: only the documented message is left.
            r#"{"type":"result","is_error":true,"result":"You've hit your session limit · resets 3:45pm"}"#,
            r#"{"type":"result","is_error":true,"result":"Not logged in · Please run /login"}"#,
        ] {
            let (err, calls) = fails_with(stdout).await;
            assert!(matches!(err, AlzinaError::AccountRejected(_)), "{stdout}: {err:?}");
            assert_eq!(calls, 1, "{stdout}");
        }
    }

    /// Output recorded from Claude Code 2.1.358: one normal reply, and one call
    /// without a login. Ids, paths, times and account details are removed.
    #[tokio::test]
    async fn recorded_cli_output_is_read_correctly() {
        let (_dir, exec) = fake(&format!(
            "cat >/dev/null; cat <<'EOF'\n{}EOF",
            include_str!("testdata/claude_code_ok.jsonl")
        ));
        assert_eq!(run(&exec, "hi").await.unwrap(), "ready");

        let (err, calls) = fails_with(include_str!("testdata/claude_code_nologin.jsonl")).await;
        assert!(matches!(&err, AlzinaError::AccountRejected(m) if m.contains("Not logged in")), "{err:?}");
        assert_eq!(calls, 1);
    }

    /// A short server throttle is not the plan's limit, although its message
    /// names it. It retries, and then costs one call, not the run.
    #[tokio::test]
    async fn a_throttle_or_an_outage_is_not_an_account_rejection() {
        const THROTTLE: &str = "API Error: Server is temporarily limiting requests (not your usage limit)";
        for stdout in [
            format!(r#"{{"type":"result","is_error":true,"api_error_status":429,"result":"{THROTTLE}"}}"#),
            format!(r#"{{"type":"rate_limit_event","rate_limit_info":{{"status":"allowed"}}}}
{{"type":"assistant","error":"rate_limit"}}
{{"type":"result","is_error":true,"api_error_status":429,"result":"{THROTTLE}"}}"#),
            r#"{"type":"rate_limit_event","rate_limit_info":{"status":"rejected"}}
{"type":"assistant","error":"server_error"}
{"type":"result","is_error":true,"api_error_status":529,"result":"x"}"#.into(),
        ] {
            let (err, calls) = fails_with(&stdout).await;
            assert!(matches!(err, AlzinaError::Orchestration(_)), "{stdout}: {err:?}");
            assert_eq!(calls, 3, "{stdout}");
        }
    }

    #[tokio::test]
    async fn the_answer_is_read_from_the_event_stream() {
        let events = [
            r#"{"type":"system","subtype":"init"}"#,
            r#"{"type":"assistant","message":{}}"#,
            r#"{"type":"result","is_error":false,"result":"ok"}"#,
            r#"{"type":"system"}"#,
        ];
        for stdout in [events.join("\n"), format!("[{}]", events.join(","))] {
            let (dir, exec) = fake(&format!("cat >/dev/null; cat <<'EOF'\n{stdout}\nEOF"));
            assert_eq!(run(&exec, "hi").await.unwrap(), "ok");
            assert!(calls(&dir)[0].contains("--output-format stream-json --verbose"));
        }
    }

    #[tokio::test]
    async fn empty_and_cut_off_replies_are_errors() {
        for (stop, want) in [("end_turn", "empty reply"), ("max_tokens", "cut off")] {
            let (_dir, exec) = fake(&format!(
                r#"cat >/dev/null; echo '{{"type":"result","stop_reason":"{stop}","result":""}}'"#
            ));
            let err = run(&exec, "hi").await.unwrap_err();
            assert!(err.contains(want), "{err}");
        }
    }

    #[tokio::test]
    async fn a_timed_out_child_is_killed() {
        let (dir, mut exec) = fake("echo $$ > \"$(dirname \"$0\")/pid\"; exec sleep 300");
        // A loaded machine can be slow to start the script. Without a pid there
        // is nothing to check yet, so allow more time.
        let mut pid = String::new();
        for secs in [2, 8, 32] {
            exec.timeout = Duration::from_secs(secs);
            assert!(run(&exec, "hi").await.unwrap_err().contains("timed out"));
            pid = std::fs::read_to_string(dir.path().join("pid")).unwrap_or_default();
            if !pid.is_empty() {
                break;
            }
        }
        assert!(!pid.is_empty(), "the script never started");
        tokio::time::sleep(Duration::from_millis(300)).await;
        let alive = std::process::Command::new("kill").args(["-0", pid.trim()]).output().unwrap();
        assert!(!alive.status.success(), "child {pid} still running");
    }

    #[test]
    fn model_slugs_map_to_cli_ids() {
        assert_eq!(cli_model("anthropic/claude-opus-4.8").unwrap(), "claude-opus-4-8");
        assert!(cli_model("google/gemini-3.8-flash").is_err());
    }

    #[test]
    fn api_keys_and_session_state_are_stripped_but_the_login_is_kept() {
        for n in ["ANTHROPIC_API_KEY", "CLAUDECODE", "CLAUDE_CODE_SESSION_ID", "CLAUDE_EFFORT"] {
            assert!(is_stripped_env(n), "{n}");
        }
        for n in ["CLAUDE_CONFIG_DIR", "CLAUDE_CODE_OAUTH_TOKEN", "PATH", "HOME"] {
            assert!(!is_stripped_env(n), "{n}");
        }
    }
}
