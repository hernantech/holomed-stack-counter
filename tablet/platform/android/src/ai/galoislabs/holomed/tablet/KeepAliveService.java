package ai.galoislabs.holomed.tablet;

import android.app.Activity;
import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Context;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.content.pm.ServiceInfo;
import android.os.Build;
import android.os.IBinder;

// Keeps the app's process alive while it is connected to a counting server, also in the background: a foreground service
// whose notification shows the server and the latest counts. Swiping the app away (closing it) stops the service.
public class KeepAliveService extends Service {
    private static final String CHANNEL = "link";
    private static final int ID = 1;
    private static final String EXTRA_TEXT = "text";
    private static KeepAliveService running;

    public static void start(Context ctx, String text) {
        if (running != null) {                      // already up: only the line changes (a restart from the background is not allowed)
            running.show(text);
            return;
        }
        if (Build.VERSION.SDK_INT >= 33 && ctx instanceof Activity
                && ctx.checkSelfPermission("android.permission.POST_NOTIFICATIONS") != PackageManager.PERMISSION_GRANTED)
            ((Activity) ctx).requestPermissions(new String[] {"android.permission.POST_NOTIFICATIONS"}, 7);
        Intent i = new Intent(ctx, KeepAliveService.class).putExtra(EXTRA_TEXT, text);
        try {
            if (Build.VERSION.SDK_INT >= 26)
                ctx.startForegroundService(i);
            else
                ctx.startService(i);
        } catch (RuntimeException e) {              // e.g. started from the background on Android 12+: stay as we are
            android.util.Log.w("HoloTablet", "keep-alive service not started: " + e);
        }
    }

    public static void update(String text) {
        if (running != null)
            running.show(text);
    }

    public static void stop(Context ctx) {
        ctx.stopService(new Intent(ctx, KeepAliveService.class));
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        running = this;
        String text = intent != null ? intent.getStringExtra(EXTRA_TEXT) : null;
        Notification n = build(text != null ? text : "Connected");
        if (Build.VERSION.SDK_INT >= 34)
            startForeground(ID, n, ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE);
        else
            startForeground(ID, n);
        return START_NOT_STICKY;
    }

    private void show(String text) {
        NotificationManager nm = (NotificationManager) getSystemService(Context.NOTIFICATION_SERVICE);
        nm.notify(ID, build(text));
    }

    private Notification build(String text) {
        NotificationManager nm = (NotificationManager) getSystemService(Context.NOTIFICATION_SERVICE);
        if (Build.VERSION.SDK_INT >= 26 && nm.getNotificationChannel(CHANNEL) == null) {
            NotificationChannel ch = new NotificationChannel(CHANNEL, "Live link", NotificationManager.IMPORTANCE_LOW);
            ch.setShowBadge(false);
            nm.createNotificationChannel(ch);
        }
        Intent open = getPackageManager().getLaunchIntentForPackage(getPackageName());
        PendingIntent pi = PendingIntent.getActivity(this, 0, open, PendingIntent.FLAG_IMMUTABLE | PendingIntent.FLAG_UPDATE_CURRENT);
        Notification.Builder b = Build.VERSION.SDK_INT >= 26 ? new Notification.Builder(this, CHANNEL) : new Notification.Builder(this);
        return b.setContentTitle("Stack counter").setContentText(text).setSmallIcon(getApplicationInfo().icon)
                .setOngoing(true).setContentIntent(pi).build();
    }

    @Override
    public void onTaskRemoved(Intent rootIntent) {  // the app was swiped away: closed means closed
        stopSelf();
    }

    @Override
    public void onDestroy() {
        running = null;
        super.onDestroy();
    }

    @Override
    public IBinder onBind(Intent intent) {
        return null;
    }
}
