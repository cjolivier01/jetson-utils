load("@rules_cc//cc:defs.bzl", "cc_library")

# The headers of an installed library are system headers: -isystem, as before
# Bazel 9 made a target's `includes` plain -I.
package(features = ["system_include_paths"])

cc_library(
    name = "rocm_sdk_core",
    srcs = [],
    hdrs = [],
    includes = [
        "include",
    ],
    visibility = ["//visibility:public"],
)

