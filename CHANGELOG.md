# armGT releases

## 0.3.5 · December 20, 2026

- shadGT now draws to the common area of differently sized color targets instead of rejecting the whole frame. Larger targets retain pixels outside that area.
- The native runtime now wakes the requested guest thread instead of broadcasting a targeted signal to every waiter.

## 0.3.4 · December 20, 2026

- Drag a single app from the themed DMG to Applications. Both renderers are bundled.
- Check for signed launcher updates from the app menu or sidebar.
- Refresh compatible stage runtimes on Play without recompiling the game. The previous library is retained for rollback.
- New Works icon, transparent sidebar mark and blue/red circuit artwork.

[Previous releases](https://github.com/0xbiel/armGT/releases)
