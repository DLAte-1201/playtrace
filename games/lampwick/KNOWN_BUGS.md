# Lampwick: defects switched on in the default build

Lampwick is the test target bundled with playtrace. The default address serves a
faulty build so that a playtest has something to find. `?bugs=0` serves the clean build.

| id | defect | how to see it |
|---|---|---|
| counter | Walking into a wall or the locked door adds a step to the step counter although the player does not move. | Press a direction that is blocked and watch the counter in the status line. |
| restart | Restart puts the room back but the key stays in the player's hand, so the door opens without picking the key up again. | Pick up the key, press R, walk to the door. |
| undo | Undo with no move to take back throws `TypeError` in the page (uncaught). | Press Z as the first input in a room. |

`tests/test_lampwick.py` checks that each defect is present in the faulty build and absent in the clean one.
