#pragma once

// Minimal test harness. Not Catch2 or GoogleTest, so that `cmake --build` needs
// no network access and the library keeps zero dependencies.

#include <cmath>
#include <cstdio>
#include <exception>
#include <functional>
#include <string>
#include <vector>

namespace testing {

struct TestCase {
    std::string name;
    std::function<void()> fn;
};

inline std::vector<TestCase>& registry() {
    static std::vector<TestCase> tests;
    return tests;
}

struct Registrar {
    Registrar(std::string name, std::function<void()> fn) {
        registry().push_back({std::move(name), std::move(fn)});
    }
};

struct Failure : std::exception {
    std::string message;
    explicit Failure(std::string m) : message(std::move(m)) {}
    [[nodiscard]] const char* what() const noexcept override { return message.c_str(); }
};

inline void fail(const std::string& msg) { throw Failure(msg); }

inline void check(bool condition, const std::string& msg) {
    if (!condition) fail(msg);
}

/// Absolute-tolerance comparison.
inline void near(double actual, double expected, double tol, const std::string& what) {
    const double diff = std::abs(actual - expected);
    if (!(diff <= tol)) {
        char buf[512];
        std::snprintf(buf, sizeof(buf),
                      "%s: expected %.12g, got %.12g (|diff| = %.3g, tol = %.3g)",
                      what.c_str(), expected, actual, diff, tol);
        fail(buf);
    }
}

/// Relative-tolerance comparison, with an absolute floor near zero.
inline void near_rel(double actual, double expected, double rel_tol,
                     const std::string& what, double abs_floor = 1e-12) {
    const double scale = std::max(std::abs(expected), abs_floor);
    const double diff = std::abs(actual - expected);
    if (!(diff / scale <= rel_tol)) {
        char buf[512];
        std::snprintf(buf, sizeof(buf),
                      "%s: expected %.12g, got %.12g (rel = %.3g, tol = %.3g)",
                      what.c_str(), expected, actual, diff / scale, rel_tol);
        fail(buf);
    }
}

inline int run_all() {
    int failed = 0;
    int passed = 0;
    for (const auto& t : registry()) {
        try {
            t.fn();
            std::printf("  \033[32mPASS\033[0m  %s\n", t.name.c_str());
            ++passed;
        } catch (const Failure& f) {
            std::printf("  \033[31mFAIL\033[0m  %s\n        %s\n", t.name.c_str(), f.what());
            ++failed;
        } catch (const std::exception& e) {
            std::printf("  \033[31mFAIL\033[0m  %s\n        unexpected exception: %s\n",
                        t.name.c_str(), e.what());
            ++failed;
        }
    }
    std::printf("\n%d passed, %d failed\n", passed, failed);
    return failed == 0 ? 0 : 1;
}

}  // namespace testing

#define TEST_CONCAT_INNER(a, b) a##b
#define TEST_CONCAT(a, b) TEST_CONCAT_INNER(a, b)

/// TEST("name") { ... }
#define TEST(name)                                                          \
    static void TEST_CONCAT(test_fn_, __LINE__)();                          \
    static const ::testing::Registrar TEST_CONCAT(test_reg_, __LINE__)(     \
        name, TEST_CONCAT(test_fn_, __LINE__));                             \
    static void TEST_CONCAT(test_fn_, __LINE__)()
