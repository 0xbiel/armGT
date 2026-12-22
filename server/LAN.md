# Private LAN Battle · Experimental

This experimental shadGT build uses GT7’s **Multiplayer → LAN Battle** menu. Each Mac runs its own copy of the game. The relay carries the game’s packets between players on a trusted LAN or private VPN. It does not provide PSN, matchmaking or official driver ratings.

GT7’s host runs the race and can’t drive. armGT runs a hidden second copy of the game as the host, so its Mac can still race.

## Connect with friends

1. Use the same GT7 and armGT versions on every Mac, with **shadGT** and one local player. GT7 1.71 is supported.
2. **Host.** Open **LAN Battle → Host**, choose the race, name the room (up to 15 characters), then **Open Room**. It takes two to three minutes and about 4 GB of memory. Keep armGT open. macOS may ask to allow incoming connections.
3. **Friends.** Open **LAN Battle → Join** and choose the room. macOS may ask to allow local network access. For a hidden room or a private VPN, use **Copy Invite** on the host and **Join with an invite**.
4. The host presses **Play** to drive too. In GT7, everyone opens **Multiplayer → LAN Battle → Search Session**, selects the room and enters the course.
5. The host presses **Start Race** when everyone is on the track. GT7 keeps a room’s track and rules until the room closes, so changing them reopens it.

With **Show on this network** on, the room is announced with Bonjour (`_armgt-lan._tcp`), including its invite. Anyone on the network can then join. Keep this on a trusted network. The connection isn’t encrypted and the relay does not verify each person’s identity. Do not expose it on the public internet. Closing the room or quitting armGT ends the session.

To host from a computer without armGT, run `python3 -B server/lan.py --bind PRIVATE_IPV4` from a source checkout and share the line it prints. The default port is 7891 for both TCP and UDP. Everyone chooses **Join**. Creating a room currently needs **Host** in armGT or `ARMGT_LAN_HOST=1`.

## Verification so far

Two GT7 1.71 processes on one Mac with separate cloned saves reached the same session at Northern Isle Speedway. The guest loaded race information, joined Practice and saw “Entry accepted” with its chosen driver name and flag. The host registered the remote car and received a position update. Its roster still showed blank names and 0/16. The combined memory guard stopped the guest during course entry. A two-Mac test and simultaneous driving are still outstanding.

## Transport

For command-line tests set `ARMGT_LAN`, `ARMGT_LAN_SLOT` (1 to 16, or `auto`) and, on the host only, `ARMGT_LAN_HOST=1`. Each relay seat gets a virtual IPv4 address from 10.71.0.1 to 10.71.0.16. Seats expire after 15 seconds without registration. UDP datagrams are limited to 1400 bytes. The relay copies discovery packets for 224.0.0.251 on port 15353 to the other seats. TCP uses outbound connections to the relay for LAN session streams and GT7’s event service on virtual port 8888. Requests to the host’s own event service stay inside that process. The guest never binds a physical port.

## Test locally

Run `python3 -B server/test_lan.py` from the repository root. `python3 server/test_relay.py COMMAND` checks any relay from the outside. For the one in the app, build the session tests as `macos/package.sh` describes and use `build/session-tests --relay` as the command. To exercise the guest socket calls, build a current native runtime and link the probe against it. On an Apple Silicon Mac with a private test stage, set `STAGE` to that stage’s absolute path and run the following.

```sh
work=$(mktemp -d)
mkdir "$work/runtime"
cp "$STAGE/runtime/libarmgt_runtime.dylib" "$work/runtime/"
xcrun clang++ -std=c++20 -arch arm64 -Icpu-arm64 -Itests tests/test_aot_lan.cpp \
  "$work/runtime/libarmgt_runtime.dylib" -o "$work/nettest"
python3 -B server/test_runtime_lan.py "$work/nettest"
```

The test spawns one loopback relay and two clients. It checks address assignment, reachability callbacks, local player IDs, broadcast, event handle cleanup, a unicast reply, local and remote event requests, TCP listen/connect/accept and bidirectional stream data including MSG_PEEK. No game files or accounts are sent. The test stops all three processes.
