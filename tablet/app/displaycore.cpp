#include "displaycore.h"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <locale>
#include <sstream>

namespace dispcore {
State stateOf(std::string_view name)
{
    if (name == "ok") return State::Ok;
    if (name == "settling") return State::Settling;
    if (name == "check") return State::Check;
    if (name == "held") return State::Held;
    if (name == "alert") return State::Alert;
    return State::Unknown;
}
const char *stateHex(State s)
{
    switch (s) {
    case State::Ok: return "#3fb6a8";
    case State::Settling: case State::Check: return "#e0a84a";
    case State::Held: case State::Alert: return "#e5736a";
    default: return "#9a9da3";
    }
}
Level levelOf(std::string_view name)
{
    if (name == "warn") return Level::Warn;
    if (name == "alert") return Level::Alert;
    return Level::Info;
}
Rgb colorOf(std::string_view name)
{
    constexpr const char *palette[] = {"#2896ff", "#6ed2c8", "#aa6ee6", "#96dc96", "#96c8ff", "#aaaaaa", "#5078c8", "#c8e6b4"};
    if (name.size() == 2 && name[0] == 'c' && name[1] >= '0' && name[1] <= '7')
        name = palette[name[1] - '0'];
    else if (name == "ok" || name == "settling" || name == "check" || name == "held" || name == "unknown" || name == "alert")
        name = stateHex(stateOf(name));
    if (name.size() != 7 || name.front() != '#') return {};
    int value = 0;
    for (char c : name.substr(1)) {
        int digit = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
        if (digit < 0) return {};
        value = value * 16 + digit;
    }
    return {(value >> 16) & 255, (value >> 8) & 255, value & 255, true};
}
NumberResult checkNumber(const NumberSpec &spec, std::string_view typed)
{
    std::string text(typed);
    std::replace(text.begin(), text.end(), ',', '.');
    std::istringstream input(text);
    input.imbue(std::locale::classic());
    double value = 0;
    if (!(input >> value) || !std::isfinite(value)) return {false, 0, "Enter a number"};
    input >> std::ws;
    if (!input.eof()) return {false, 0, "Enter a number"};
    if (spec.integer && std::trunc(value) != value) return {false, 0, "Enter a whole number"};
    if ((spec.hasMin && value < spec.min) || (spec.hasMax && value > spec.max)) {
        std::ostringstream bounds;
        bounds.imbue(std::locale::classic());
        bounds << std::setprecision(15) << "Enter a number ";
        if (spec.hasMin && spec.hasMax) bounds << "from " << spec.min << " to " << spec.max;
        else if (spec.hasMin) bounds << "of at least " << spec.min;
        else bounds << "of at most " << spec.max;
        return {false, 0, bounds.str()};
    }
    return {true, value, {}};
}
bool NotifyOnce::first(const std::string &scope, const std::string &id)
{
    const Key key{scope, id};
    if (m_seen.count(key)) return false;
    if (!m_capacity) return true;
    m_seen.insert(key);
    m_order.push_back(key);
    if (m_order.size() > m_capacity) {
        m_seen.erase(m_order.front());
        m_order.pop_front();
    }
    return true;
}
} // namespace dispcore
