# Copyright © 2026 Omamobile Contributors
# SPDX-License-Identifier: MIT

pvr_volcanic_device_info_test = executable(
  'pvr_volcanic_device_info_test',
  files('pvr_volcanic_device_info_test.c'),
  include_directories : [
    inc_imagination,
    inc_include,
    inc_src,
  ],
  link_with : [libpowervr_common],
  dependencies : [dep_csbgen, idep_mesautil],
  c_args : [imagination_c_args, no_override_init_args],
)

test(
  'pvr_volcanic_device_info',
  pvr_volcanic_device_info_test,
  suite : ['imagination'],
)

pvr_volcanic_csbgen_test = executable(
  'pvr_volcanic_csbgen_test',
  [
    files('pvr_volcanic_csbgen_test.c'),
    files('../vulkan/volcanic/pvr_volcanic_csb.c'),
    files('../vulkan/volcanic/pvr_volcanic_formats.c'),
  ],
  include_directories : [
    include_directories('../vulkan'),
    include_directories('../vulkan/winsys'),
    inc_imagination,
    inc_include,
    inc_src,
  ],
  link_with : [libpowervr_common],
  dependencies : [dep_csbgen, idep_mesautil, idep_vulkan_runtime_headers, idep_vulkan_util_headers],
  c_args : [imagination_c_args, no_override_init_args, '-DPVR_BUILD_ARCH_VOLCANIC'],
)

test(
  'pvr_volcanic_csbgen',
  pvr_volcanic_csbgen_test,
  suite : ['imagination', 'csbgen'],
)

pvr_volcanic_compiler_test = executable(
  'pvr_volcanic_compiler_test',
  files('pvr_volcanic_compiler_test.c'),
  include_directories : [
    inc_imagination,
    inc_powervr_compiler,
    inc_include,
    inc_compiler,
    inc_src,
  ],
  link_with : [libpowervr_compiler, libpowervr_common],
  dependencies : [dep_csbgen, idep_nir, idep_mesautil],
  c_args : [imagination_c_args, no_override_init_args],
)

test(
  'pvr_volcanic_compiler',
  pvr_volcanic_compiler_test,
  suite : ['imagination', 'compiler'],
)
