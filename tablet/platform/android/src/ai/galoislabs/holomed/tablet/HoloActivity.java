package ai.galoislabs.holomed.tablet;

import android.content.pm.PackageManager;
import org.qtproject.qt.android.bindings.QtActivity;

// Let Qt handle its permissions too; the app's notification request also releases queued alerts.
public class HoloActivity extends QtActivity {
    @Override
    public void onRequestPermissionsResult(int requestCode, String[] permissions, int[] grantResults) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);
        if (requestCode == 7)
            KeepAliveService.notificationPermissionResult(this,
                grantResults.length > 0 && grantResults[0] == PackageManager.PERMISSION_GRANTED);
    }
}
