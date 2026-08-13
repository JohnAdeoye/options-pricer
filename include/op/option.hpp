#pragma once

#include <stdexcept>
#include <string>
#include <string_view>

namespace op {

enum class OptionType { Call, Put };

enum class Exercise { European, American };

[[nodiscard]] inline std::string_view to_string(OptionType t) noexcept {
    return t == OptionType::Call ? "call" : "put";
}

[[nodiscard]] inline std::string_view to_string(Exercise e) noexcept {
    return e == Exercise::European ? "european" : "american";
}

/// A vanilla option and its market context.
///
/// `q` is a continuous dividend yield, so the same code covers equity index
/// options (q = dividend yield) and FX options (q = foreign rate).
struct Option {
    double S{100.0};       ///< Spot.
    double K{100.0};       ///< Strike.
    double r{0.05};        ///< Continuously compounded risk-free rate.
    double q{0.0};         ///< Continuous dividend yield.
    double sigma{0.2};     ///< Annualised volatility.
    double T{1.0};         ///< Time to expiry in years.
    OptionType type{OptionType::Call};
    Exercise exercise{Exercise::European};

    [[nodiscard]] constexpr double payoff(double spot) const noexcept {
        return type == OptionType::Call ? (spot > K ? spot - K : 0.0)
                                        : (K > spot ? K - spot : 0.0);
    }

    void validate() const {
        if (!(S > 0.0)) throw std::domain_error("spot must be positive");
        if (!(K > 0.0)) throw std::domain_error("strike must be positive");
        if (!(sigma >= 0.0)) throw std::domain_error("volatility must be non-negative");
        if (!(T >= 0.0)) throw std::domain_error("time to expiry must be non-negative");
    }
};

/// First- and second-order sensitivities.
///
/// Units: delta per 1.0 of spot, gamma per 1.0 squared, vega per 1.0 of vol
/// (not per vol point), theta per year, rho per 1.0 of rate.
struct Greeks {
    double price{0.0};
    double delta{0.0};
    double gamma{0.0};
    double vega{0.0};
    double theta{0.0};
    double rho{0.0};
    double vanna{0.0};  ///< d(delta)/d(sigma)
    double volga{0.0};  ///< d(vega)/d(sigma)
};

struct MCResult {
    Greeks greeks{};
    double std_error{0.0};
    double ci_lower{0.0};
    double ci_upper{0.0};
    std::size_t paths{0};
    double control_variate_beta{0.0};
};

}  // namespace op
