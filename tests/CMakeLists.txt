include(FetchContent)

FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG        v1.14.0
)

set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

add_executable(matlab_ode_cpp_tests
    test_linear_algebra.cpp
    test_solvers_accuracy.cpp
    test_solvers_features.cpp
    test_regressions.cpp
)

target_link_libraries(matlab_ode_cpp_tests
    PRIVATE
        ode-solvers
        lin-alg
        GTest::gtest_main
)

include(GoogleTest)
gtest_discover_tests(matlab_ode_cpp_tests)
