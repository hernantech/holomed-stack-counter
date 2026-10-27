# RealSense setup from a paired client

This requires the updated tablet app and `offload.portal` on the Jetson. Rebuild and
install the iPad app to see these controls; deploying the server alone does not
update an already installed app. Older single-feed servers retain their existing UI.

1. Pair/connect to the local Jetson viewer or the cloud viewer as usual.
2. In the camera controls, open **RealSense setup (on the Jetson)**.
3. Select **USB** for a RealSense plugged into the Jetson. Optionally enter its
   serial and a supported color profile. Blank fields use the first device and
   1280×720 at 30 fps. USB needs the RealSense SDK, device access, and the selected
   profile on the Jetson. Or select **RTSP camera** and enter the complete
   `rtsp://[user:password@]host[:port]/path` URL reachable from the Jetson.
4. Press **Save / apply RealSense**. A pending acknowledgement confirms the request
   was accepted. The Jetson status then shows saved/inactive, active, or an error.
   Saving an inactive source does not open a camera session or check its connection.
5. To activate it, choose RealSense as **Priority feed**, or choose **Priority +
   previews** / **All feeds** after configuring all required feeds. **View feed**
   changes only this client's focus. Saving setup does not change forwarding or
   inference policy or any client's selected view.

Saving an active RealSense source closes its old camera session and invalidates its
video/results identity before opening its replacement. Other feed sessions and
identities remain stable. A failure leaves RealSense unavailable with a visible
error; it does not claim the replacement is ready. After correcting the connection,
SDK, serial or profile, save again to retry. USB source dimensions are its actual
color profile; a 720p USB profile is not 4K.

The Jetson persists the complete configuration atomically as `sources.json` with
mode `0600` in the portal's `--folder`. This file contains RTSP credentials and must
be treated as private. The tablet does not save the URL in its settings and clears
the password-masked field after sending. Cloud forwarding proxies the authenticated
setup command to the Jetson; the cloud does not persist source configuration.
Viewer state and command replies return only the source type, redacted host/port,
USB profile, pending status and sanitized errors. URL path/query/credentials are not
returned. Client setup accepts USB or `rtsp://` only, with bounded inputs; files,
shell commands and arbitrary source adapters are rejected.

Saved setup reloads on portal restart. An explicit `--camera-url realsense=...`
overrides the saved RealSense configuration for that startup; remove that override
to restore the saved client selection on subsequent restarts. Existing PTZ CLI
settings and legacy single-stream `offload.edge` behavior are unchanged.

The control protocol is the existing paired viewer `cmd` with
`op: "configure_source"` and `args: {"feed_id":"realsense", "type":"usb",
"serial":"", "width":1280, "height":720, "fps":30}` or
`args: {"feed_id":"realsense", "type":"rtsp", "url":"rtsp://..."}`. The operation
is global and works even when the client's selected view is a different feed.
