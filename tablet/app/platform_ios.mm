// iOS services. Compiled with ARC (CMakeLists).
#include "platform.h"

#import <AVFoundation/AVFoundation.h>
#import <UIKit/UIKit.h>
#include <sys/utsname.h>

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

void keepAliveText(const QString &) {}

void moveToBackground() {}                           // no Back on iPadOS
QVariantMap videoDecodeLimits() { return {}; }       // the iPads in use decode the cameras' 4K HEVC

} // namespace platform
