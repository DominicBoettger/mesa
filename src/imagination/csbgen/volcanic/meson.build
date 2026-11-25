# Copyright © 2025 Imagination Technologies Ltd.
# SPDX-License-Identifier: MIT

# [GAP-CSB-VDM] / [GAP-CSB-PPP]: Volcanic-specific VDMCTRL and TA_STATE (PPP)
# packet bitfields are not yet verified by clean-room public sources and are
# intentionally omitted rather than copied blindly from Rogue.
pvr_xml_files = [
  'cdm.xml',
  'cr.xml',
  'ipf.xml',
  'kmd_stream.xml',
  'lls.xml',
  'pbestate.xml',
  'pds.xml',
  'texstate.xml',
]

foreach f : pvr_xml_files
  _name = '@0@.h'.format(f.split('.')[0])
  pvr_xml_pack += custom_target(
    _name,
    input : ['../gen_pack_header.py', f],
    output : _name,
    command : [prog_python, '@INPUT@'],
    capture : true,
  )
endforeach
