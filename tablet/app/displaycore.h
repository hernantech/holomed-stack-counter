// Display protocol decisions shared with the Qt-free executable checks.
#pragma once
#include <cstddef>
#include <deque>
#include <set>
#include <string>
#include <string_view>
#include <utility>

namespace dispcore {
enum class State { Ok, Settling, Check, Held, Unknown, Alert };
State stateOf(std::string_view name);
const char *stateHex(State s);
enum class Level { Info, Warn, Alert };
Level levelOf(std::string_view name);
struct Rgb { int r = 0, g = 0, b = 0; bool ok = false; };
Rgb colorOf(std::string_view name);
struct NumberSpec { bool hasMin = false, hasMax = false, integer = false; double min = 0, max = 0; };
struct NumberResult { bool ok = false; double value = 0; std::string error; };
NumberResult checkNumber(const NumberSpec &spec, std::string_view typed);
class NotifyOnce {
public:
    explicit NotifyOnce(std::size_t capacity = 256) : m_capacity(capacity) {}
    bool first(const std::string &scope, const std::string &id);
private:
    using Key = std::pair<std::string, std::string>;
    std::size_t m_capacity;
    std::deque<Key> m_order;
    std::set<Key> m_seen;
};
} // namespace dispcore
