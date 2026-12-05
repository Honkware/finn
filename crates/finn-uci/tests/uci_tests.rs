use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};
use std::thread;
use std::time::Duration;

fn run_uci_session(commands: &[&str]) -> Vec<String> {
    let bin = env!("CARGO_BIN_EXE_finn");
    let mut child = Command::new(bin)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn finn binary");

    let mut stdin = child.stdin.take().expect("stdin pipe");
    let mut reader = BufReader::new(child.stdout.take().expect("stdout pipe"));
    let mut lines = Vec::new();
    let mut buf = String::new();

    for cmd in commands {
        writeln!(stdin, "{cmd}").expect("write uci cmd");
        stdin.flush().expect("flush uci cmd");
        let wait_prefix = if *cmd == "uci" {
            Some("uciok")
        } else if *cmd == "isready" {
            Some("readyok")
        } else if cmd.starts_with("go movetime")
            || cmd.starts_with("go wtime")
            || cmd.starts_with("go depth")
            || cmd.starts_with("go nodes")
            || *cmd == "stop"
        {
            Some("bestmove ")
        } else {
            if *cmd == "go infinite" {
                thread::sleep(Duration::from_millis(60));
            }
            None
        };
        if let Some(prefix) = wait_prefix {
            loop {
                buf.clear();
                let n = reader.read_line(&mut buf).expect("read stdout line");
                assert!(n > 0, "unexpected EOF waiting for {prefix}; got {lines:?}");
                let line = buf.trim_end_matches(['\r', '\n']).to_string();
                let matched = line.starts_with(prefix);
                lines.push(line);
                if matched {
                    break;
                }
            }
        }
    }
    drop(stdin);

    loop {
        buf.clear();
        let n = reader.read_line(&mut buf).expect("drain stdout");
        if n == 0 {
            break;
        }
        lines.push(buf.trim_end_matches(['\r', '\n']).to_string());
    }
    let status = child.wait().expect("wait finn exit");
    assert!(status.success(), "finn exited non-zero: {status}");
    lines
}

#[test]
fn uci_handshake_options_and_movetime_search() {
    let lines = run_uci_session(&[
        "uci",
        "setoption name Threads value 2",
        "setoption name GpuThreads value 2",
        "setoption name GPUs value 0",
        "setoption name Hash value 16",
        "setoption name ArenaMB value 16",
        "setoption name Move Overhead value 35",
        "setoption name Ponder value false",
        "setoption name OwnBook value false",
        "isready",
        "ucinewgame",
        "position startpos moves e2e4 e7e5",
        "go movetime 80",
        "quit",
    ]);

    assert!(lines.iter().any(|l| l == "uciok"), "missing uciok: {lines:?}");
    assert!(
        lines.iter().any(|l| l == "readyok"),
        "missing readyok: {lines:?}"
    );
    assert!(
        lines.iter().any(|l| l.contains("option name ArenaMB")),
        "missing ArenaMB option"
    );
    assert!(
        lines.iter().any(|l| l.contains("option name Move Overhead")),
        "missing Move Overhead option"
    );
    assert!(
        lines.iter().any(|l| l.starts_with("info depth ") && l.contains(" tbhits ")),
        "missing info depth/tbhits line: {lines:?}"
    );
    let best = lines
        .iter()
        .find(|l| l.starts_with("bestmove "))
        .expect("missing bestmove");
    assert!(!best.contains("0000"), "unexpected null bestmove: {best}");
}

#[test]
fn uci_finds_mate_in_1_and_handles_go_infinite_stop() {
    let lines = run_uci_session(&[
        "uci",
        "setoption name Threads value 2",
        "setoption name GpuThreads value 1",
        "setoption name ArenaMB value 16",
        "isready",
        "position fen 6k1/5ppp/8/8/8/8/8/3R2K1 w - - 0 1",
        "go movetime 120",
        "position startpos",
        "go infinite",
        "stop",
        "quit",
    ]);

    let bestmoves: Vec<&String> = lines
        .iter()
        .filter(|l| l.starts_with("bestmove "))
        .collect();
    assert_eq!(bestmoves.len(), 2, "expected 2 bestmoves, got: {lines:?}");
    assert!(
        bestmoves[0].starts_with("bestmove d1d8"),
        "expected back-rank mate d1d8, got: {}",
        bestmoves[0]
    );
    assert!(
        !bestmoves[1].contains("0000"),
        "infinite+stop returned null move: {}",
        bestmoves[1]
    );
}

#[test]
fn uci_clock_search_across_consecutive_moves() {
    let lines = run_uci_session(&[
        "uci",
        "setoption name Threads value 2",
        "setoption name GpuThreads value 1",
        "setoption name ArenaMB value 16",
        "isready",
        "ucinewgame",
        "position startpos",
        "go wtime 2500 btime 2500 winc 50 binc 50",
        "position startpos moves e2e4 e7e5",
        "go wtime 2400 btime 2400 winc 50 binc 50",
        "quit",
    ]);

    let bestmoves: Vec<&String> = lines
        .iter()
        .filter(|l| l.starts_with("bestmove "))
        .collect();
    assert_eq!(bestmoves.len(), 2, "expected 2 bestmoves, got: {lines:?}");
    for bm in bestmoves {
        assert!(!bm.contains("0000"), "unexpected null move: {bm}");
    }
}

#[test]
fn uci_ab_only_mode_finds_mate_and_searches_startpos() {
    let lines = run_uci_session(&[
        "uci",
        "setoption name SearchMode value AbOnly",
        "setoption name Threads value 2",
        "setoption name Hash value 16",
        "isready",
        "position fen 6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1",
        "go depth 4",
        "position startpos",
        "go movetime 80",
        "quit",
    ]);

    assert!(
        lines
            .iter()
            .any(|l| l.contains("option name SearchMode type combo default Hybrid")),
        "missing SearchMode UCI option: {lines:?}"
    );
    let bestmoves: Vec<&String> = lines
        .iter()
        .filter(|l| l.starts_with("bestmove "))
        .collect();
    assert_eq!(bestmoves.len(), 2, "expected 2 bestmoves, got: {lines:?}");
    assert!(
        bestmoves[0].starts_with("bestmove d1d8"),
        "AbOnly expected back-rank mate d1d8, got: {}",
        bestmoves[0]
    );
    assert!(
        !bestmoves[1].contains("0000"),
        "AbOnly startpos returned null move: {}",
        bestmoves[1]
    );
}

#[test]
fn uci_ab_primary_mode_finds_mate_and_searches_startpos() {
    let lines = run_uci_session(&[
        "uci",
        "setoption name SearchMode value AbPrimary",
        "setoption name Threads value 2",
        "setoption name Hash value 16",
        "isready",
        "position fen 6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1",
        "go depth 4",
        "position startpos",
        "go movetime 80",
        "quit",
    ]);

    assert!(
        lines
            .iter()
            .any(|l| l.contains("option name SearchMode") && l.contains("var AbPrimary")),
        "missing AbPrimary variant in SearchMode UCI option: {lines:?}"
    );
    let bestmoves: Vec<&String> = lines
        .iter()
        .filter(|l| l.starts_with("bestmove "))
        .collect();
    assert_eq!(bestmoves.len(), 2, "expected 2 bestmoves, got: {lines:?}");
    assert!(
        bestmoves[0].starts_with("bestmove d1d8"),
        "AbPrimary expected back-rank mate d1d8, got: {}",
        bestmoves[0]
    );
    assert!(
        !bestmoves[1].contains("0000"),
        "AbPrimary startpos returned null move: {}",
        bestmoves[1]
    );
}


