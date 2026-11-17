package ai.galoislabs.holomed.tablet;

import android.content.Context;
import android.content.Intent;
import android.net.Uri;
import android.util.Log;

import androidx.core.content.FileProvider;

import java.io.File;

// The Stats tab's "Export CSV": hands a file the app wrote to the system share sheet (ACTION_SEND). The file lives in the app's
// files folder, which the manifest's FileProvider (Qt's qtprovider, files-path) covers.
public class ShareHelper {
    public static boolean share(Context ctx, String path, String mime, String title) {
        try {
            Uri uri = FileProvider.getUriForFile(ctx, ctx.getPackageName() + ".qtprovider", new File(path));
            Intent send = new Intent(Intent.ACTION_SEND);
            send.setType(mime);
            send.putExtra(Intent.EXTRA_STREAM, uri);
            send.putExtra(Intent.EXTRA_SUBJECT, title);
            send.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
            Intent chooser = Intent.createChooser(send, title);
            chooser.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
            ctx.startActivity(chooser);
            return true;
        } catch (Exception e) {
            Log.w("HoloTablet", "share failed: " + e);
            return false;
        }
    }
}
