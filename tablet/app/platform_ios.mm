// iOS services. Compiled with ARC (CMakeLists).
#include "platform.h"

#include <QWindow>

#import <AVFoundation/AVFoundation.h>
#import <UIKit/UIKit.h>
#import <UserNotifications/UserNotifications.h>
#include <sys/utsname.h>

// UNUserNotificationCenter holds its delegate weakly; keep one for the app lifetime.
@interface HoloAlertDelegate : NSObject <UNUserNotificationCenterDelegate>
@end
@implementation HoloAlertDelegate
- (void)userNotificationCenter:(UNUserNotificationCenter *)center
      willPresentNotification:(UNNotification *)notification
        withCompletionHandler:(void (^)(UNNotificationPresentationOptions))completionHandler
{
    (void)center;
    (void)notification;
    completionHandler(UNNotificationPresentationOptionBanner | UNNotificationPresentationOptionList | UNNotificationPresentationOptionSound);
}
@end

// The Apple Pencil's double tap. UIPencilInteraction holds its delegate weakly; attachPencilInteraction keeps one for the
// app lifetime. The tap arrives through pencilInteractionDidTap: on iOS 17.0 to 17.4 and through
// pencilInteraction:didReceiveTap: from 17.5 (the old method is deprecated there and is skipped, so a tap counts once).
@interface HoloPencilDelegate : NSObject <UIPencilInteractionDelegate>
@property (nonatomic, copy) void (^onTap)(void);
@end
@implementation HoloPencilDelegate
- (void)deliverTap
{
    // Settings > Apple Pencil > double-tap set to Off: the user does not want the app to act on it
    if (UIPencilInteraction.preferredTapAction == UIPencilPreferredActionIgnore)
        return;
    if (self.onTap)
        self.onTap();
}
- (void)pencilInteractionDidTap:(UIPencilInteraction *)interaction
{
    (void)interaction;
    if (@available(iOS 17.5, *))
        return;
    [self deliverTap];
}
- (void)pencilInteraction:(UIPencilInteraction *)interaction didReceiveTap:(UIPencilInteractionTap *)tap API_AVAILABLE(ios(17.5))
{
    (void)interaction;
    (void)tap;
    [self deliverTap];
}
@end

namespace platform {

QString deviceName()
{
    return QString::fromNSString([UIDevice currentDevice].name);
}

QString deviceModel()
{
    struct utsname u;
    uname(&u);
    return QString::fromLatin1(u.machine);    // e.g. iPad8,12
}

void keepScreenOn(bool on)
{
    dispatch_async(dispatch_get_main_queue(), ^{
        [UIApplication sharedApplication].idleTimerDisabled = on ? YES : NO;
    });
}

// ------------------------------------------------------------------ background keep-alive
// iOS suspends a backgrounded app within seconds. With the `audio` background mode and a playing audio session the
// process keeps running, so the link stays up and the counts keep arriving. The session plays silence and mixes with
// other audio (it never interrupts music or calls and does not show in Now Playing). For sideloaded builds: App Store
// review does not accept audio used only to stay alive (Picture in Picture of the live view is the reviewable route).
namespace {
AVAudioEngine *gEngine = nil;
AVAudioPlayerNode *gPlayer = nil;
id gInterruptObserver = nil;

void startSilence()
{
    AVAudioSession *s = [AVAudioSession sharedInstance];
    NSError *err = nil;
    [s setCategory:AVAudioSessionCategoryPlayback mode:AVAudioSessionModeDefault
           options:AVAudioSessionCategoryOptionMixWithOthers error:&err];
    [s setActive:YES error:&err];
    if (!gEngine) {
        gEngine = [[AVAudioEngine alloc] init];
        gPlayer = [[AVAudioPlayerNode alloc] init];
        [gEngine attachNode:gPlayer];
        AVAudioFormat *fmt = [[AVAudioFormat alloc] initStandardFormatWithSampleRate:22050 channels:1];
        [gEngine connect:gPlayer to:gEngine.mainMixerNode format:fmt];
        AVAudioPCMBuffer *buf = [[AVAudioPCMBuffer alloc] initWithPCMFormat:fmt frameCapacity:22050];
        buf.frameLength = 22050;                     // one second of zeros, looped
        if (![gEngine startAndReturnError:&err]) {
            NSLog(@"keep-alive: audio engine failed: %@", err);
            gEngine = nil;
            gPlayer = nil;
            return;
        }
        [gPlayer scheduleBuffer:buf atTime:nil options:AVAudioPlayerNodeBufferLoops completionHandler:nil];
    } else if (!gEngine.isRunning) {
        [gEngine startAndReturnError:&err];
    }
    [gPlayer play];
    if (!gInterruptObserver) {                       // a call or Siri stops the session: start again when it ends
        gInterruptObserver = [[NSNotificationCenter defaultCenter]
            addObserverForName:AVAudioSessionInterruptionNotification object:nil queue:[NSOperationQueue mainQueue]
                    usingBlock:^(NSNotification *n) {
                        NSNumber *type = n.userInfo[AVAudioSessionInterruptionTypeKey];
                        if (gEngine && type.unsignedIntegerValue == AVAudioSessionInterruptionTypeEnded)
                            startSilence();
                    }];
    }
}

void stopSilence()
{
    if (gInterruptObserver) {
        [[NSNotificationCenter defaultCenter] removeObserver:gInterruptObserver];
        gInterruptObserver = nil;
    }
    if (gEngine) {
        [gPlayer stop];
        [gEngine stop];
        gPlayer = nil;
        gEngine = nil;
        [[AVAudioSession sharedInstance] setActive:NO withOptions:AVAudioSessionSetActiveOptionNotifyOthersOnDeactivation error:nil];
    }
}
} // namespace

void backgroundKeepAlive(bool on, const QString &)
{
    dispatch_async(dispatch_get_main_queue(), ^{
        if (on)
            startSilence();
        else
            stopSilence();
    });
}

void alert(const QString &title, const QString &text)
{
    NSString *heading = title.toNSString(), *body = text.toNSString();
    dispatch_async(dispatch_get_main_queue(), ^{
        static HoloAlertDelegate *delegate;
        static dispatch_once_t once;
        dispatch_once(&once, ^{ delegate = [[HoloAlertDelegate alloc] init]; });
        UNUserNotificationCenter *center = [UNUserNotificationCenter currentNotificationCenter];
        center.delegate = delegate;
        // The system prompts only while authorization is undetermined; send the first alert after approval too.
        [center requestAuthorizationWithOptions:(UNAuthorizationOptionAlert | UNAuthorizationOptionSound | UNAuthorizationOptionBadge)
                              completionHandler:^(BOOL granted, NSError *error) {
            if (!granted) {
                if (error) NSLog(@"alert authorization: %@", error);
                return;
            }
            UNMutableNotificationContent *content = [[UNMutableNotificationContent alloc] init];
            content.title = heading;
            content.body = body;
            content.sound = [UNNotificationSound defaultSound];
            UNNotificationRequest *request = [UNNotificationRequest requestWithIdentifier:[[NSUUID UUID] UUIDString]
                                                                                  content:content trigger:nil];
            [center addNotificationRequest:request withCompletionHandler:^(NSError *sendError) {
                if (sendError) NSLog(@"alert: %@", sendError);
            }];
        }];
    });
}

void attachPencilInteraction(QWindow *window, std::function<void()> onDoubleTap)
{
    if (!window || !onDoubleTap)
        return;
    UIView *view = (__bridge UIView *)reinterpret_cast<void *>(window->winId());   // Qt's QUIView; winId() creates the window if need be
    if (!view)
        return;
    static HoloPencilDelegate *delegate;
    static UIPencilInteraction *interaction;
    delegate = [[HoloPencilDelegate alloc] init];
    delegate.onTap = ^{ onDoubleTap(); };
    if (@available(iOS 17.5, *)) {
        interaction = [[UIPencilInteraction alloc] initWithDelegate:delegate];
    } else {
        interaction = [[UIPencilInteraction alloc] init];
        interaction.delegate = delegate;
    }
    [view addInteraction:interaction];
}

bool shareFile(const QString &path, const QString &mime, const QString &title)
{
    (void)mime;
    NSURL *url = [NSURL fileURLWithPath:path.toNSString()];
    NSString *subject = title.toNSString();
    dispatch_async(dispatch_get_main_queue(), ^{
        UIWindow *window = nil;
        for (UIScene *scene in [UIApplication sharedApplication].connectedScenes) {
            if (![scene isKindOfClass:[UIWindowScene class]])
                continue;
            for (UIWindow *w in ((UIWindowScene *)scene).windows)
                if (w.isKeyWindow) { window = w; break; }
            if (window)
                break;
        }
        UIViewController *top = window.rootViewController;
        while (top.presentedViewController)
            top = top.presentedViewController;
        if (!top)
            return;
        UIActivityViewController *sheet = [[UIActivityViewController alloc] initWithActivityItems:@[url] applicationActivities:nil];
        [sheet setValue:subject forKey:@"subject"];
        // On the iPad the sheet is a popover and crashes without an anchor: the middle of the window
        UIPopoverPresentationController *popover = sheet.popoverPresentationController;
        if (popover) {
            popover.sourceView = top.view;
            popover.sourceRect = CGRectMake(CGRectGetMidX(top.view.bounds), CGRectGetMidY(top.view.bounds), 1, 1);
        }
        [top presentViewController:sheet animated:YES completion:nil];
    });
    return true;
}

void keepAliveText(const QString &) {}

void moveToBackground() {}                           // no Back on iPadOS
QVariantMap videoDecodeLimits() { return {}; }       // the iPads in use decode the cameras' 4K HEVC

} // namespace platform
