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
import android.media.AudioAttributes;
import android.provider.Settings;
import java.util.LinkedHashMap;
import java.util.Map;

// Keeps the app's process alive while it is connected to a counting server, also in the background: a foreground service
// whose notification shows the server and the latest counts. Swiping the app away (closing it) stops the service.
public class KeepAliveService extends Service {
    private static final String CHANNEL = "link";
    private static final int ID = 1;
    private static final String EXTRA_TEXT = "text";
    private static KeepAliveService running;
    private static final String ALERTS = "alerts";
    private static boolean permissionRequested;
    private static final Map<Integer, Notification> pendingAlerts = new LinkedHashMap<>();

    public static void alert(Context ctx, int id, String title, String text) {
        NotificationManager nm = (NotificationManager) ctx.getSystemService(Context.NOTIFICATION_SERVICE);
        if (nm.getNotificationChannel(ALERTS) == null) {
            NotificationChannel channel = new NotificationChannel(ALERTS, "Alerts", NotificationManager.IMPORTANCE_HIGH);
            channel.setSound(Settings.System.DEFAULT_NOTIFICATION_URI,
                new AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_NOTIFICATION)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION).build());
            nm.createNotificationChannel(channel);
        }
        Intent open = ctx.getPackageManager().getLaunchIntentForPackage(ctx.getPackageName());
        Notification.Builder builder = new Notification.Builder(ctx, ALERTS)
            .setContentTitle(title).setContentText(text).setStyle(new Notification.BigTextStyle().bigText(text))
            .setSmallIcon(ctx.getApplicationInfo().icon).setAutoCancel(true);
        if (open != null)
            builder.setContentIntent(PendingIntent.getActivity(ctx, id, open,
                PendingIntent.FLAG_IMMUTABLE | PendingIntent.FLAG_UPDATE_CURRENT));
        Notification notification = builder.build();
        if (Build.VERSION.SDK_INT >= 33
                && ctx.checkSelfPermission("android.permission.POST_NOTIFICATIONS") != PackageManager.PERMISSION_GRANTED) {
            // Preserve the first alert while the system permission dialog is open.
            if (pendingAlerts.size() >= 256) pendingAlerts.remove(pendingAlerts.keySet().iterator().next());
            pendingAlerts.put(id, notification);
            requestNotificationPermission(ctx);
            return;
        }
        nm.notify(id, notification);
    }

    private static void requestNotificationPermission(Context ctx) {
        if (!permissionRequested && Build.VERSION.SDK_INT >= 33 && ctx instanceof Activity
                && ctx.checkSelfPermission("android.permission.POST_NOTIFICATIONS") != PackageManager.PERMISSION_GRANTED) {
            permissionRequested = true;
            ((Activity) ctx).requestPermissions(new String[] {"android.permission.POST_NOTIFICATIONS"}, 7);
        }
    }

    public static void notificationPermissionResult(Context ctx, boolean granted) {
        if (granted) {
            NotificationManager nm = (NotificationManager) ctx.getSystemService(Context.NOTIFICATION_SERVICE);
            for (Map.Entry<Integer, Notification> alert : pendingAlerts.entrySet()) nm.notify(alert.getKey(), alert.getValue());
        }
        pendingAlerts.clear();
    }

    public static void start(Context ctx, String text) {
        if (running != null) {                      // already up: only the line changes (a restart from the background is not allowed)
            running.show(text);
            return;
        }
        requestNotificationPermission(ctx);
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
