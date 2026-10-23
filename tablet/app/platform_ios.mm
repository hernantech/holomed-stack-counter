#include "platform.h"

#import <UIKit/UIKit.h>
#include <sys/utsname.h>

namespace platform {

QString deviceName()
{
    @autoreleasepool {
        return QString::fromNSString([UIDevice currentDevice].name);
    }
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

} // namespace platform
