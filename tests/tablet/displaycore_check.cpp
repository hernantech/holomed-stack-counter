#include "displaycore.h"
#include <cstdio>
#include <iostream>
using namespace dispcore;
void number(const char *name, NumberSpec spec, const char *typed) {
    const auto r = checkNumber(spec, typed);
    std::cout << "number." << name << "=";
    if (r.ok) std::printf("ok:%g\n", r.value);
    else std::cout << "error:" << r.error << "\n";
}
int main() {
    for (const char *s : {"ok", "settling", "check", "held", "unknown", "alert", "bogus"})
        std::cout << "state." << s << "=" << stateHex(stateOf(s)) << "\n";
    for (const char *s : {"c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7", "#A1b2C3", "held", "red", "c8"}) {
        auto c = colorOf(s);
        std::cout << "color." << s << "=";
        if (c.ok) std::printf("#%02x%02x%02x\n", c.r, c.g, c.b);
        else std::cout << "invalid\n";
    }
    number("plain", {}, "12"); number("comma", {}, " 7,5 ");
    number("empty", {}, ""); number("abc", {}, "abc");
    number("fraction", {false, false, true, 0, 0}, "7.5");
    number("high", {true, true, false, 0, 60}, "61");
    number("low", {true, true, false, 0, 60}, "-1");
    number("min_only", {true, false, false, 0, 0}, "-1");
    number("max_only", {false, true, false, 0, 60}, "61");
    NotifyOnce n;
    std::cout << "notify.first=" << n.first("feed", "id") << "\n";
    std::cout << "notify.repeat=" << n.first("feed", "id") << "\n";
    bool any = false;
    for (int i = 0; i < 100; ++i) any |= n.first("feed", "id");
    std::cout << "notify.hundred_repeats=" << any << "\n";
    std::cout << "notify.other_scope=" << n.first("global", "id") << "\n";
    std::cout << "notify.other_id=" << n.first("feed", "other") << "\n";
    for (int i = 0; i < 256; ++i) n.first("feed", std::to_string(i));
    std::cout << "notify.after_256_newer=" << n.first("feed", "id") << "\n";
}
