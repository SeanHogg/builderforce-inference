//! `bfi ps` as a user runs it: the real binary, its own environment, a server's reply.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::process::Command;

/// What `bfi ps`, run with `BFI_BACKEND=vulkan`, prints for a server that answers `reply`.
fn ps(reply: &str) -> String {
    let server = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = server.local_addr().unwrap().port().to_string();
    let response = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}",
        reply.len()
    );
    // Not joined: were `bfi` to fail before it asks, the assertion below says so.
    std::thread::spawn(move || {
        let (mut socket, _) = server.accept().unwrap();
        let (mut request, mut chunk) = (Vec::new(), [0u8; 1024]);
        while !request.windows(4).any(|w| w == b"\r\n\r\n") {
            match socket.read(&mut chunk).unwrap() {
                0 => break,
                n => request.extend_from_slice(&chunk[..n]),
            }
        }
        socket.write_all(response.as_bytes()).unwrap();
    });
    let out = Command::new(env!("CARGO_BIN_EXE_bfi"))
        .args(["ps", "--port", &port])
        .env("BFI_BACKEND", "vulkan")
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8(out.stdout).unwrap()
}

#[test]
fn regression_ps_shows_the_servers_device_not_this_processs_backend() {
    // regression: DEVICE was `BFI_BACKEND` of the `bfi ps` process, the server's reply
    // having no device to show.
    let shown = ps(r#"{"models":[{"name":"m","model":"m","context_length":4096,"device":"cpu"}]}"#);
    assert!(shown.lines().any(|l| l.split_whitespace().take(2).eq(["m", "cpu"])), "{shown}");
    assert!(!shown.contains("vulkan"), "{shown}");
}

#[test]
fn regression_ps_does_not_guess_the_device_of_a_server_that_does_not_say() {
    let shown = ps(r#"{"models":[{"name":"m","model":"m","context_length":4096}]}"#);
    assert!(shown.lines().any(|l| l.split_whitespace().take(2).eq(["m", "unknown"])), "{shown}");
    assert!(!shown.contains("vulkan"), "{shown}");
}
