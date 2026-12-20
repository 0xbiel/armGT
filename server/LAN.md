# Private LAN Battle · Experimental

This experimental shadGT build uses GT7’s **Multiplayer → LAN Battle** menu. Each Mac runs its own copy of the game. The relay carries the game’s packets between players on a trusted LAN or private VPN. It does not provide PSN, matchmaking or official driver ratings.

**The host has a race-control role.** In the tested room, the host opened the track and had Spectate, Steward Mode and Start Race controls. We could not confirm a driving slot for the host. Plan on a separate host if two friends both want to drive. This configuration still needs testing.

## Connect with friends

1. Use the same GT7 version on every Mac. armGT 0.3.9 targets GT7 1.71. Refresh the native runtime on each Mac before testing.
2. On one computer, start the relay from the extracted [armGT 0.3.9 source archive](https://github.com/0xbiel/armGT/archive/refs/tags/v0.3.9.zip) or checkout with `python3 -B server/lan.py --bind PRIVATE_IPV4`. Substitute that computer’s private LAN or VPN IPv4 address. Leave the terminal open. The default port is 7891 for both TCP and UDP. The default address without `--bind` is loopback, which only works on the same computer.
3. Share the printed `ARMGT_LAN=…` line privately with the other players. In armGT choose **shadGT**, one local player and **Overview → Local accounts → Private LAN Battle**. Enable it and paste the same invite on each Mac. Choose a different player number from 1 to 16 on each. Only the room creator should select **I’ll create the room**.
4. Press **Play**, then open **Multiplayer → LAN Battle**. The invite applies to this launch only. An unavailable relay or occupied player number starts the game offline.
5. The host chooses **Create Room**, enters a room name such as `armGT1` and chooses a circuit. The local room-name dictionary accepts armGT, Race, Practice, Friends, Room, Test or Grand Prix with up to three digits. Once the circuit loads, select **Host Menu** (the crown) → **Allow Track Entry**. The host stays on “Preparing Room” until this step.
6. Guests choose **Search Session**, select the room and check the track and settings. Select **Enter** (the green check), fill in **Driver Name** and **Country/Region** if prompted and select **OK**. The game’s LAN driver form is separate from the launcher profile.

Keep this on a trusted network. The invite travels in clear text and the relay does not verify each person’s identity. Do not expose it on the public internet. Stop the relay with Control-C to end the session. Restarting it generates a new invite.

## Verification so far

Two GT7 1.71 processes on one Mac with separate cloned saves reached the same session at Northern Isle Speedway. The guest loaded race information, joined Practice and saw “Entry accepted” with its chosen driver name and flag. The host registered the remote car and received a position update. Its roster still showed blank names and 0/16. The combined memory guard stopped the guest during course entry. A two-Mac test and simultaneous driving are still outstanding.

## Transport

For command-line tests set `ARMGT_LAN`, `ARMGT_LAN_SLOT` and, on the host only, `ARMGT_LAN_HOST=1`. Each relay seat gets a virtual IPv4 address from 10.71.0.1 to 10.71.0.16. Seats expire after 15 seconds without registration. UDP datagrams are limited to 1400 bytes. The relay copies discovery packets for 224.0.0.251 on port 15353 to the other seats. TCP uses outbound connections to the relay for LAN session streams and GT7’s event service on virtual port 8888. Requests to the host’s own event service stay inside that process. The guest never binds a physical port.

## Test locally

Run `python3 -B server/test_lan.py` from the repository root. To exercise the guest socket calls, build a current native runtime and link the probe against it. On an Apple Silicon Mac with a private test stage, set `STAGE` to that stage’s absolute path and run the following.

```sh
work=$(mktemp -d)
mkdir "$work/runtime"
cp "$STAGE/runtime/libarmgt_runtime.dylib" "$work/runtime/"
xcrun clang++ -std=c++20 -arch arm64 -Icpu-arm64 -Itests tests/test_aot_lan.cpp \
  "$work/runtime/libarmgt_runtime.dylib" -o "$work/nettest"
python3 -B server/test_runtime_lan.py "$work/nettest"
```

The test spawns one loopback relay and two clients. It checks address assignment, reachability callbacks, local player IDs, broadcast, event handle cleanup, a unicast reply, local and remote event requests, TCP listen/connect/accept and bidirectional stream data including MSG_PEEK. No game files or accounts are sent. The test stops all three processes.
