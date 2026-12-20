"""Packaging tools extracted from pinned Ubuntu .debs.

The @dpkg_tools repository (MODULE.bazel) extracts three .debs into one tree:
  * dpkg         — /usr/bin/dpkg-deb (the .deb builder) + /usr/share/dpkg data
  * dpkg-dev     — /usr/bin/dpkg-shlibdeps (runtime-dependency generator)
  * libdpkg-perl — /usr/share/perl5/Dpkg* (the perl modules the script uses)

//packaging consumes these files directly: the binaries as tools, and the
Dpkg.pm / cputable markers to derive PERL5LIB / DPKG_DATADIR at run time.
"""

package(default_visibility = ["//visibility:public"])

exports_files([
    "usr/bin/dpkg-deb",
    "usr/bin/dpkg-shlibdeps",
    "usr/share/perl5/Dpkg.pm",
    "usr/share/dpkg/cputable",
])

# dpkg-shlibdeps loads every table under /usr/share/dpkg (cputable, ostable,
# abitable, tupletable, ...) and every module under /usr/share/perl5, so stage
# the whole trees; the Dpkg.pm / cputable labels above serve as path markers
# for PERL5LIB / DPKG_DATADIR.
filegroup(
    name = "dpkg_data",
    srcs = glob(["usr/share/dpkg/**"]),
)

filegroup(
    name = "dpkg_perl",
    srcs = glob(["usr/share/perl5/**"]),
)
