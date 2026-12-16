#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

namespace armgt::direct::air {

// Forward declarations and generated helper definitions are shared between
// blocks. SSA names are function-local. The module writer emits a complete
// self-contained textual Metal IR unit for the installed assembler.
class Builder {
public:
    Builder() { body_.reserve(4096); }

    [[nodiscard]] std::string Name() { return "%r" + std::to_string(next_++); }
    [[nodiscard]] std::string Assign(std::string_view expression) {
        // Most guest ALU operands are 32-bit register bits interpreted as
        // float for one instruction. Reuse both directions in this block.
        if (expression.starts_with("bitcast ")) {
            constexpr std::string_view as_float = "bitcast i32 ";
            constexpr std::string_view as_uint = "bitcast float ";
            const bool fp = expression.starts_with(as_float) && expression.ends_with(" to float");
            const bool ui = expression.starts_with(as_uint) && expression.ends_with(" to i32");
            if (fp || ui) {
                auto src = expression.substr(fp ? as_float.size() : as_uint.size());
                src.remove_suffix(fp ? 9 : 7);
                if (src.starts_with('%') && src.find(' ') == std::string_view::npos) {
                    const std::string value(src);
                    if (auto it = casts_.find(value); it != casts_.end()) return it->second;
                    auto name = Name();
                    Define(name, expression);
                    casts_.emplace(value, name);
                    casts_.emplace(name, value);
                    return name;
                }
            }
        }
        auto name = Name();
        Define(name, expression);
        return name;
    }
    void Define(std::string_view name, std::string_view expression) {
        body_.append("  ").append(name).append(" = ").append(expression).push_back('\n');
    }
    void Emit(std::string_view text) {
        body_.append("  ").append(text).push_back('\n');
    }
    void Label(std::string_view label) {
        casts_.clear();
        body_.append(label).append(":\n");
    }
    void Declare(std::string_view declaration) {
        if (seen_.emplace(declaration).second)
            declarations_.append(declaration).push_back('\n');
    }
    [[nodiscard]] const std::string& Body() const noexcept { return body_; }
    [[nodiscard]] const std::string& Declarations() const noexcept { return declarations_; }
    [[nodiscard]] const std::unordered_set<std::string>& UniqueDeclarations() const noexcept {
        return seen_;
    }
    [[nodiscard]] std::string TakeBody() {
        casts_.clear();
        std::string result;
        result.swap(body_);
        return result;
    }

private:
    std::uint32_t next_{};
    std::unordered_map<std::string,std::string> casts_;
    std::unordered_set<std::string> seen_;
    std::string body_;
    std::string declarations_;
};

} // namespace armgt::direct::air
