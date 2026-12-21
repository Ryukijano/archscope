# Connectors

Version 1. This file is the specification; `archscope/connectors.py` implements it, and `tests/test_connectors.py` parses every JSON example below.

The archscope app links to three parts that can run in other processes or on other machines:

| Link | What it is | Served by |
|---|---|---|
| `station` | the simulator or robot | `archscope.isaac.server`, or your own `Station` behind `rpc.serve_polled` |
| `policy` | the model that picks actions | `archscope policy module:Class` |
| `stream` | the simulator's interactive WebRTC page | Isaac Sim's livestream and a web viewer |

A connector says where one link is and which key it uses. A connector file holds the app's connectors.

## Connector file

```json
{
  "archscope_connectors": 1,
  "station": {"address": "tcp://127.0.0.1:8796", "key": "default"},
  "policy": {"address": "tcp://gpu-box.lan:8797", "key": "env:ARCHSCOPE_POLICY_KEY"},
  "stream": {"address": "http://{host}:8211/"}
}
```

- `archscope_connectors` is the version, `1`. A reader refuses any other value.
- `station`, `policy` and `stream` are optional. A reader refuses any other top-level field, and any field in a link other than `address` and `key`.
- A `station` or `policy` address is `tcp://HOST:PORT`.
- A `stream` address is an `http` or `https` URL. `{host}` in it stands for the host name the browser used to open the app, so one file works from any machine on the network. A stream has no `key`: Isaac Sim's livestream has no authentication of its own.
- `key` is a reference to where the key is kept, never the key itself. A missing `key` means `default`.

The app reads `~/.config/archscope/connectors.json` (under `$XDG_CONFIG_HOME` when set), or the file given with `--connectors`. The Connections panel writes the same file. It holds no keys, but it says where they are, so it is written with mode 0600.

## Keys

A key is `asc_` followed by 43 URL-safe base64 characters (32 random bytes). `archscope key new FILE` writes one to a file only you can read.

Key files written by archscope 0.1 hold 32 raw bytes. Readers take such a file's key to be those bytes as 64 lowercase hex characters. That text is what `archscope key show` prints, what you paste or put in an environment variable, and what the handshake uses.

A `key` reference has one of four forms:

| Reference | The key is read from |
|---|---|
| `default` | this user's key file, `~/.config/archscope/rpc.key`, created on first use (or the file named by `$ARCHSCOPE_KEY_FILE`) |
| `env:NAME` | the environment variable `NAME` |
| `file:PATH` | a key file; `~` is expanded |
| `saved:NAME` | `~/.config/archscope/keys.json`, where the Connections panel saves keys pasted into it, mode 0600 |

The fingerprint of a key is the first 8 hex characters of `SHA-256("archscope-key\0" + key)`, where `key` is its text. Both ends of a link print it at startup and the Connections panel shows it, so you can check that two machines hold the same key without showing either.

Keys are never passed on the command line, where other users can read them in the process list. Servers take a reference: `--key env:NAME`, never the key.

## Handshake

Station and policy servers speak archscope protocol 2 over TCP. Each frame is an 8-byte big-endian length, a JSON header of that length, then the binary buffers the header lists. A connection opens like this, where each nonce is 32 random lowercase hex characters and `key` is the key's text:

1. The server sends `{"archscope_rpc": 2, "nonce": S}`.
2. The client sends `{"mac": HMAC-SHA256(key, "archscope-rpc-2:client:" + S + ":" + C), "nonce": C}`.
3. The server checks the MAC in constant time. If it matches, the server sends `{"ok": true, "mac": HMAC-SHA256(key, "archscope-rpc-2:server:" + S + ":" + C)}`. Otherwise it sends `{"error": "unauthorized"}` and closes the connection.
4. The client checks the server's MAC. If it does not match, the client closes the connection and reports that the server could not prove it holds the key.

MACs are hex. Both ends prove they hold the key, so a server that accepts any client cannot pass as connected. The key never crosses the network, and an answer captured from one connection fails against the next pair of nonces. A client that receives no greeting within 10 s reports that the server is not archscope, or is archscope 0.1, which used a different handshake.

After the handshake, traffic is not encrypted. Camera frames, prompts and actions cross the network in the clear. Across a network you do not trust, run the link over SSH port forwarding, WireGuard or Tailscale.

## Linking two machines

On the GPU machine, make a key and serve the policy on every interface:

```bash
archscope key new ~/.config/archscope/lab.key
archscope policy my_policy.py:MyPolicy --host 0.0.0.0 --key file:~/.config/archscope/lab.key
```

Copy the key to the machine running the app, for example with `scp`, or paste it into the Connections panel. Then use a connector file like this one:

```json
{
  "archscope_connectors": 1,
  "station": {"address": "tcp://127.0.0.1:8796"},
  "policy": {"address": "tcp://gpu-box.lan:8797", "key": "file:~/.config/archscope/lab.key"}
}
```

`archscope connectors check` tests every link in the file and prints each one's state and key fingerprint. It exits non-zero if any link fails.

## Connections panel

The app's Connections button opens one card per link. Each card shows:

- the address;
- where the key comes from;
- the key's fingerprint;
- one of these states: `connected`, `set` (a stream: the app has its address but cannot check it), `in process`, `not set`, `unreachable`, `wrong key`, `not archscope` or `error`.

Test opens the link, asks the other end what it is, and closes the link again. A failed test still shows the fingerprint of the key it tried, to compare with the one the server printed. Connect replaces the app's link and saves the connector file; if the new link fails, the app keeps the link it had. A key pasted into a card is saved as `saved:<link>`, for example `saved:policy`, only once the link works, and is not shown again.

Every POST to the app must be JSON (`Content-Type: application/json`), so a plain form post from another site is refused. Requests that test or change connections must also carry an `Origin`, when the browser sends one, that matches the app's host, so a page from another site open in the same browser cannot use them. A request from the machine running the app may change connections. A request from any other machine must also send the app's key in the `X-Archscope-Key` header; the page asks for it once per browser tab. `archscope key app`, run where the app runs, prints that key.

The app's key is kept in `~/.config/archscope/app.key` and is not a link key. It is separate because over plain HTTP the header crosses the network in the clear, like everything else the page sends.

## Compatibility

- A reader of version 1 refuses files whose `archscope_connectors` is not `1` and names the field it does not know, so a file written for a later version fails at load and not halfway through a run.
- New link kinds or fields will come with a new version number.
- archscope 0.1 servers and clients do not speak protocol 2. Upgrade both ends of a link together.
