# Thor deploy

`deploy.sh` ships a commit to the Thor: the camera-side portal (`holomed-portal.service`, a systemd user service) and the local box (one container with the engine-only worker and the TrayVision engine). Run it from a checkout on a machine that can SSH to the Thor (`THOR` defaults to `user@thor.example`). The header of the script has the layout on the Thor and what is and is not built.

```
deploy/thor/deploy.sh [REV] [--no-box] [--keep-boot]   ship REV (default HEAD), switch, restart, verify
deploy/thor/deploy.sh --status                         what is deployed and whether it is healthy
deploy/thor/deploy.sh --rollback [--no-box]            back to the previous release (and its box image)
```

| Option | Effect | Without it (default) |
|---|---|---|
| `--no-box` | Does not build or start the local box container, and does not check the engine image. The portal's single worker slot stays free for a remote worker such as the H100. Writes no `box.env`. | Builds `holomed-box:<sha>` and starts it; it takes the worker slot. |
| `--keep-boot` | Leaves `holomed-portal.service`'s enable/disable state as it is (the service is still restarted into the new release). | `systemctl --user enable` runs, so the portal starts at boot. |

Use `--no-box` on `--rollback` too if the box must stay off; a rollback after a `--no-box` deploy needs no `box.env.prev`.
