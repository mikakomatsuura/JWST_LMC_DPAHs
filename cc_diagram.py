#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jun 17 18:43:06 2026

replicate the colour-colour diagram in Matsuura et al. 2014 but WISE data, instead of Spitzer

@author: mikako
"""

from astropy.table import Table, join
import matplotlib.pyplot as plt
import numpy as np
import re

list_dir = '/Users/mikako/work/data/JWST/LMC_DPAHs/CCD/'

#Greg Sloan's post-AGB sample
file1 = list_dir+ 'mcpagb.pos_1_ed_2MASS_WISE.tbl'
file1a = list_dir+ 'mcpagb.pos_1_ed_2MASS.tbl'
file1b = list_dir+ 'mcpagb.pos_1_ed_WISE.tbl'
file1c = list_dir+ 'mcpagb.pos_1_ed_SAGE.tbl'
file1d = list_dir+ 'mcpagb.pos_1_ed_SAGE_MIPS24.tbl'
file2 = list_dir+ 'mcc.pos_1_2MASS_WISE.tbl'
file2a = list_dir+ 'mcc.pos_1_2MASS.tbl'
file2b = list_dir+ 'mcc.pos_1_WISE.tbl'
file2c = list_dir+ 'mcc.pos_1_SAGE.tbl'
file2d = list_dir+ 'mcc.pos_1_SAGE_MIPS24.tbl'

file3a = list_dir+ 'ERO_2MASS.list'
file3b = list_dir+ 'ERO_WISE.list'
file3c = list_dir+ 'ERO_SAGE.list'
file3d = list_dir+ 'ERO_SAGE_MIPS24.list'
file4a = list_dir+ 'cioni_orich_2MASS.list'
file4b = list_dir+ 'cioni_orich_WISE.list'
file4c = list_dir+ 'cioni_orich_SAGE.list'
file4d = list_dir+ 'cioni_orich_SAGE_MIPS24.list'
file5a = list_dir+ 'himass_2MASS.dat'
file5b = list_dir+ 'himass_WISE.dat'
file5c = list_dir+ 'himass_SAGE.dat'
file5d = list_dir+ 'himass_SAGE_MIPS24.dat'
file6a = list_dir+ 'kontizas_2MASS.dat'
file6b = list_dir+ 'kontizas_WISE.dat'
file6c = list_dir+ 'kontizas_SAGE.dat'
file6d = list_dir+ 'kontizas_SAGE_MIPS24.dat'
file7a = list_dir+ 'sage_mips_2MASS.txt'
file7b = list_dir+ 'sage_mips_WISE.txt'
file7c = list_dir+ 'sage_mips_SAGE.txt'
file7d = list_dir+ 'sage_mips_SAGE_MIPS24.txt'
file8a = list_dir+ 'groenewgen/martin_2MASS.txt'
file8b = list_dir+ 'groenewgen/martin_WISE.txt'
file8c = list_dir+ 'groenewgen/martin_SAGE.txt'
file8d = list_dir+ 'groenewgen/martin_SAGE_MIPS24.txt'

file10 = list_dir+ 'sagespec_all.tbl'
file10a = list_dir+ 'sagespec_all_2MASS.txt'
file10b = list_dir+ 'sagespec_all_WISE.txt'
file10c = list_dir+ 'sagespec_all_SAGE.txt'
file10d = list_dir+ 'sagespec_all_SAGE_MIPS24.txt'

file21  = list_dir+ 'jwst_target_ed.tbl'
file21a = list_dir+ 'jwst_target_2MASS.tbl'
file21b = list_dir+ 'jwst_target_WISE.tbl'
file21c = list_dir+ 'jwst_target_SAGE.tbl'
file21d = list_dir+ 'jwst_target_SAGE_MIPS24.tbl'
file21f = list_dir+ 'jwst_target_SAGE_SMC.tbl'
file21g = list_dir+ 'jwst_target_SAGE_SMC_MIPS24.tbl'


file_isochrone1 = list_dir+ 'isochrone/isochrone_LMC_metallicity.dat'

def read_catalog(path, required=True, format=None):
	formats = [format] if format else ['ipac', 'ascii.ipac', 'ascii']
	for table_format in formats:
		try:
			return Table.read(path, format=table_format)
		except Exception as exc:
			last_exc = exc
	if required:
		raise last_exc
	print(f"Warning: could not read {path}: {type(last_exc).__name__}")
	return None


def read_vizier_fixed_width_table(path):
	with open(path, 'r', encoding='utf-8') as handle:
		lines = handle.read().splitlines()

	separator_index = None
	for index, line in enumerate(lines[:-1]):
		if re.fullmatch(r'[- ]+', line) and re.match(r'\s*\d+', lines[index + 1]):
			separator_index = index
			break

	if separator_index is None:
		raise ValueError(f'Could not locate the data header separator in {path}')

	spans = [(match.start(), match.end() - 1) for match in re.finditer(r'-+', lines[separator_index])]
	column_names = [
		'SSID', 'Name', 'SSTISAGE', 'MACHO', 'Per', 'Per2',
		'u_Per', 'OGLE', 'PerO', 'Class', 'RAJ2000', 'DEJ2000'
	]

	if len(spans) != len(column_names):
		raise ValueError(
			f'Expected {len(column_names)} columns but found {len(spans)} in {path}'
		)

	data_lines = [line for line in lines[separator_index + 1:] if line.strip()]
	return Table.read(
		data_lines,
		format='ascii.fixed_width_no_header',
		names=column_names,
		col_starts=[start for start, _ in spans],
		col_ends=[end for _, end in spans],
	)


def merge_catalog_columns(tbl_a, tbl_b, key='cntr_01'):
	merged = tbl_a.copy()
	for column_name in tbl_b.colnames:
		if column_name == key or column_name in merged.colnames:
			continue
		merged[column_name] = tbl_b[column_name]
	return merged


def _column_missing_mask(column):
	values = np.asarray(column)
	missing = np.zeros(len(values), dtype=bool)
	if hasattr(column, 'mask'):
		missing |= np.asarray(column.mask)
	if values.dtype.kind == 'f':
		missing |= ~np.isfinite(values)
	elif values.dtype.kind in {'U', 'S', 'O'}:
		text = np.char.strip(values.astype(str))
		lower = np.char.lower(text)
		missing |= (
			(text == '')
			| (text == '--')
			| (lower == 'nan')
			| (lower == 'none')
			| (lower == 'null')
		)
	return missing


def merge_same_targets_fill_nulls(tbl_base, *additional_tables):
	"""Merge same-target tables row-wise and fill nulls from later tables."""
	merged = tbl_base.copy()
	for table_index, tbl in enumerate(additional_tables, start=1):
		if len(tbl) != len(merged):
			raise ValueError(
				f'Row-count mismatch during tbl21 merge at table {table_index}: '
				f'{len(merged)} vs {len(tbl)}'
			)
		for column_name in tbl.colnames:
			if column_name not in merged.colnames:
				merged[column_name] = tbl[column_name]
				continue
			base_missing = _column_missing_mask(merged[column_name])
			if not np.any(base_missing):
				continue
			source_missing = _column_missing_mask(tbl[column_name])
			fill_mask = base_missing & ~source_missing
			if np.any(fill_mask):
				merged[column_name][fill_mask] = tbl[column_name][fill_mask]
	return merged


def cross_match_catalogs(tbl_a, tbl_b, *additional_tables, key='cntr_01'):
	"""Cross match two or more catalogs on a shared key."""
	result = tbl_a
	for merge_index, tbl in enumerate((tbl_b, *additional_tables), start=1):
		if result is None or tbl is None:
			raise ValueError('Cannot cross match empty catalogs.')
		if key not in result.colnames or key not in tbl.colnames:
			print(
				f"Warning: falling back to row-wise merge because {key!r} is missing "
				f"from one catalog."
			)
			result = merge_catalog_columns(result, tbl, key=key)
		else:
			try:
				result = join(
					result,
					tbl,
					keys=key,
					join_type='inner',
					uniq_col_name='{col_name}_{table_name}',
					table_names=['base', f'm{merge_index}']
				)
			except Exception as exc:
				if type(exc).__name__ == 'TableMergeError':
					print(
						'Warning: duplicate headers during join; '
						'falling back to merge without duplicate columns.'
					)
					result = merge_catalog_columns(result, tbl, key=key)
				else:
					raise
	return result


def read_isochrone_with_header_line(path, header_line=14):
	"""Read an isochrone table where a specific file line contains column names."""
	return Table.read(
		path,
		format='ascii.commented_header',
		header_start=header_line - 1,
		data_start=header_line + 1
	)


def mips24_mag_from_flux_mjy(flux_mjy, zeropoint_mjy=7170.0):
	"""Convert MIPS24 flux density (mJy) to Vega magnitude."""
	flux = np.asarray(flux_mjy, dtype=float)
	mag = np.full(flux.shape, np.nan)
	valid = np.isfinite(flux) & (flux > 0)
	mag[valid] = -2.5 * np.log10(flux[valid] / zeropoint_mjy)
	return mag


# Read the text table into an Astropy Table.
tbl1 = read_catalog(file1)
tbl1a = read_catalog(file1a)
tbl1b = read_catalog(file1b)
tbl1c = read_catalog(file1c)
tbl1d = read_catalog(file1d)
tbl2 = read_catalog(file2)
tbl2a = read_catalog(file2a)
tbl2b = read_catalog(file2b)
tbl2c = read_catalog(file2c)
tbl2d = read_catalog(file2d)

tbl3a = read_catalog(file3a)
tbl3b = read_catalog(file3b)
tbl3c = read_catalog(file3c)
tbl3d = read_catalog(file3d)
tbl4a = read_catalog(file4a)
tbl4b = read_catalog(file4b)
tbl4c = read_catalog(file4c)
tbl4d = read_catalog(file4d)
tbl5a = read_catalog(file5a)
tbl5b = read_catalog(file5b, required=False)
tbl5c = read_catalog(file5c)
tbl5d = read_catalog(file5d)
tbl6a = read_catalog(file6a, required=False, format='ipac')
tbl6b = read_catalog(file6b, required=False, format='ipac')
tbl6c = read_catalog(file6c)
tbl6d = read_catalog(file6d)

tbl7a = read_catalog(file7a, required=False)
tbl7b = read_catalog(file7b, required=False)
tbl7c = read_catalog(file7c)
tbl7d = read_catalog(file7d)
tbl8a = read_catalog(file8a, required=False)
tbl8b = read_catalog(file8b, required=False)
tbl8c = read_catalog(file8c)
tbl8d = read_catalog(file8d)

tbl10 = read_vizier_fixed_width_table(file10)
tbl10a = read_catalog(file10a)
tbl10b = read_catalog(file10b)
tbl10c = read_catalog(file10c)
tbl10d = read_catalog(file10d)

tbl21 = read_catalog(file21)
tbl21a = read_catalog(file21a)
tbl21b = read_catalog(file21b)
tbl21c = read_catalog(file21c)
tbl21d = read_catalog(file21d)
tbl21f = read_catalog(file21f)
tbl21g = read_catalog(file21g)

# read the isochrone data into an Astropy Table.
tbl_isochrone1 = read_isochrone_with_header_line(file_isochrone1, header_line=14)

# Cross match catalogs using the shared counter key.
tbl2_wise = cross_match_catalogs(tbl2a, tbl2b)
tbl3_wise = cross_match_catalogs(tbl3a, tbl3b)
tbl4_wise = cross_match_catalogs(tbl4a, tbl4b)
tbl5_wise = cross_match_catalogs(tbl5a, tbl5b)
tbl6_wise = cross_match_catalogs(tbl6a, tbl6b)
tbl7_wise = cross_match_catalogs(tbl7a, tbl7b)
tbl8_wise = cross_match_catalogs(tbl8a, tbl8b)


tbl1_sage = cross_match_catalogs(tbl1a, tbl1c, tbl1d)
tbl2_sage = cross_match_catalogs(tbl2a, tbl2c, tbl2d)
tbl3_sage = cross_match_catalogs(tbl3a, tbl3c, tbl3d)
tbl4_sage = cross_match_catalogs(tbl4a, tbl4c, tbl4d)
tbl5_sage = cross_match_catalogs(tbl5a, tbl5c, tbl5d)
tbl6_sage = cross_match_catalogs(tbl6a, tbl6c, tbl6d)
tbl7_sage = cross_match_catalogs(tbl7a, tbl7c, tbl7d)
tbl8_sage = cross_match_catalogs(tbl8a, tbl8c, tbl8d)



# SAGE-Spec cross match across base and matched catalogs.
tbl10['cntr_01'] = np.asarray(tbl10['SSID'], dtype=int)
tbl10_all = cross_match_catalogs(tbl10, tbl10a, tbl10b, tbl10c, tbl10d, key='cntr_01')

# JWST target; SAGE and SAGE-SMC merged with 2MASS and WISE data.
tbl21_all = merge_same_targets_fill_nulls(
	tbl21,
	tbl21a,
	tbl21b,
	tbl21c,
	tbl21d,
	tbl21f,
	tbl21g,
)

target_names = [
	'S029', 'L011', '05073', '06111', 'J004441',
	'05110', '05360', '058'	]




# Plot color-color diagram using IRAC8 and MIPS24.
# Original WISE-based colors (kept as additional lines for reference).
x1_wise = tbl1['k_m'] - tbl1['w3mpro']
y1_wise = tbl1['k_m'] - tbl1['w4mpro']
x2_wise = tbl2['k_m'] - tbl2['w3mpro']
y2_wise = tbl2['k_m'] - tbl2['w4mpro']
x3_wise = tbl3_wise['k_m'] - tbl3_wise['w3mpro']
y3_wise = tbl3_wise['k_m'] - tbl3_wise['w4mpro']
x4_wise = tbl4_wise['k_m'] - tbl4_wise['w3mpro']
y4_wise = tbl4_wise['k_m'] - tbl4_wise['w4mpro']
x5_wise = tbl5_wise['k_m'] - tbl5_wise['w3mpro']
y5_wise = tbl5_wise['k_m'] - tbl5_wise['w4mpro']
x6_wise = tbl6_wise['k_m'] - tbl6_wise['w3mpro']
y6_wise = tbl6_wise['k_m'] - tbl6_wise['w4mpro']
x7_wise = tbl7_wise['k_m'] - tbl7_wise['w3mpro']
y7_wise = tbl7_wise['k_m'] - tbl7_wise['w4mpro']
x8_wise = tbl8_wise['k_m'] - tbl8_wise['w3mpro']
y8_wise = tbl8_wise['k_m'] - tbl8_wise['w4mpro']

x10_wise = tbl10_all['k_m'] - tbl10_all['w3mpro']
y10_wise = tbl10_all['k_m'] - tbl10_all['w4mpro']

x21_wise = tbl21_all['k_m'] - tbl21_all['w3mpro']
y21_wise = tbl21_all['k_m'] - tbl21_all['w4mpro']

tbl10_oagb = tbl10_all[tbl10_all['Class'] == 'O-AGB']
x10_oagb_wise = tbl10_oagb['k_m'] - tbl10_oagb['w3mpro']
y10_oagb_wise = tbl10_oagb['k_m'] - tbl10_oagb['w4mpro']
tbl10_class = np.char.strip(np.asarray(tbl10_all['Class'], dtype=str))
mask_c_agb = tbl10_class == 'C-AGB'
mask_o_pagb = (tbl10_class == 'O-PAGB') | (tbl10_class == 'O-PAGB (RV Tau)')
mask_c_pagb = tbl10_class == 'C-PAGB'
mask_o_pn = tbl10_class == 'O-PN'
mask_c_pn = tbl10_class == 'C-PN'
plt_wise_classes = {
	'O-PAGB': ('red', '*', mask_o_pagb),
	'O-PN': ('pink', 'v', mask_o_pn),
}



# IRAC8/MIPS24 colors used for plotting.
x1 = tbl1_sage['k_m'] - tbl1_sage['mag8_0']
y1 = tbl1_sage['k_m'] - tbl1_sage['mag24']

x2 = tbl2_sage['k_m'] - tbl2_sage['mag8_0']
y2 = tbl2_sage['k_m'] - tbl2_sage['mag24']

x3 = tbl3_sage['k_m'] - tbl3_sage['mag8_0']
y3 = tbl3_sage['k_m'] - tbl3_sage['mag24']

x4 = tbl4_sage['k_m'] - tbl4_sage['mag8_0']
y4 = tbl4_sage['k_m'] - tbl4_sage['mag24']
x5 = tbl5_sage['k_m'] - tbl5_sage['mag8_0']
y5 = tbl5_sage['k_m'] - tbl5_sage['mag24']
x6 = tbl6_sage['k_m'] - tbl6_sage['mag8_0']
y6 = tbl6_sage['k_m'] - tbl6_sage['mag24']
x7 = tbl7_sage['k_m'] - tbl7_sage['mag8_0']
y7 = tbl7_sage['k_m'] - tbl7_sage['mag24']
x8 = tbl8_sage['k_m'] - tbl8_sage['mag8_0']
y8 = tbl8_sage['k_m'] - tbl8_sage['mag24']

x10 = tbl10_all['k_m'] - tbl10_all['mag8_0']
y10 = tbl10_all['k_m'] - tbl10_all['mag24']


x21 = tbl21_all['k_m'] - tbl21_all['mag8_0']
y21 = tbl21_all['k_m'] - tbl21_all['mag24']

# Filter isochrone data by initial mass (Mini)
iso1 = tbl_isochrone1[tbl_isochrone1['Mini'] == 0.9886363149]
iso2 = tbl_isochrone1[tbl_isochrone1['Mini'] == 2.000]
iso3 = tbl_isochrone1[tbl_isochrone1['Mini'] == 2.7791669369]
iso4 = tbl_isochrone1[tbl_isochrone1['Mini'] == 4.001]
iso5 = tbl_isochrone1[tbl_isochrone1['Mini'] == 4.7092885971]

# Extract the corresponding color indices
x_i_wise = tbl_isochrone1['Ksmag'] - tbl_isochrone1['W3mag']
y_i_wise = tbl_isochrone1['Ksmag'] - tbl_isochrone1['W4mag']
x_i = tbl_isochrone1['Ksmag'] - tbl_isochrone1['IRAC_8.0mag']
y_i = tbl_isochrone1['Ksmag'] - tbl_isochrone1['MIPS_24mag']

iso_co_above_1 = tbl_isochrone1['C_O'] >= 1
iso_co_below_1 = tbl_isochrone1['C_O'] < 1

# Extract rows with x_i > 4
mask_x_i_gt4 = x_i > 4
tbl_isochrone_x_i_gt4 = tbl_isochrone1[mask_x_i_gt4]
x_i_gt4 = x_i[mask_x_i_gt4]
y_i_gt4 = y_i[mask_x_i_gt4]

xi1 = iso1['Ksmag'] - iso1['IRAC_8.0mag']
yi1 = iso1['Ksmag'] - iso1['MIPS_24mag']
xi2 = iso2['Ksmag'] - iso2['IRAC_8.0mag']
yi2 = iso2['Ksmag'] - iso2['MIPS_24mag']
xi3 = iso3['Ksmag'] - iso3['IRAC_8.0mag']
yi3 = iso3['Ksmag'] - iso3['MIPS_24mag']
xi4 = iso4['Ksmag'] - iso4['IRAC_8.0mag']
yi4 = iso4['Ksmag'] - iso4['MIPS_24mag']
xi5 = iso5['Ksmag'] - iso5['IRAC_8.0mag']
yi5 = iso5['Ksmag'] - iso5['MIPS_24mag']
iso1_co_above_1 = iso1['C_O'] >= 1
iso2_co_below_1 = iso2['C_O'] < 1
iso2_co_above_1 = iso2['C_O'] >= 1
iso3_co_below_1 = iso3['C_O'] < 1
iso3_co_above_1 = iso3['C_O'] >= 1
iso4_co_below_1 = iso4['C_O'] < 1
iso4_co_above_1 = iso4['C_O'] >= 1
iso5_co_below_1 = iso5['C_O'] < 1
iso5_co_above_1 = iso5['C_O'] >= 1






cbf = {
	'orange': '#E69F00',
	'sky_blue': '#56B4E9',
	'bluish_green': '#009E73',
	'yellow': '#F0E442',
	'blue': '#0072B2',
	'vermillion': '#D55E00',
	'reddish_purple': '#CC79A7',
	'black': '#000000',
	'gray': '#999999'
}

###### Figure for WISE colors

plt.figure(figsize=(9, 8))
#plt.scatter(x5_wise, y5_wise, s=0.7, alpha=0.85, color='black', marker='o', label='(Hi Mass)')
#plt.scatter(x7_wise, y7_wise, s=0.7, alpha=0.85, color='black', marker='o', label='(MIPS)')
plt.scatter(x6_wise, y6_wise, s=2, alpha=0.85, color='blue', marker='o', label='C-rich (Kontizas)')
plt.scatter(x3_wise, y3_wise, s=2, alpha=0.85, color='blue', marker='o', label='C-rich (ERO)')
plt.scatter(x2_wise, y2_wise, s=2, alpha=0.85, color='blue', marker='o', label='C-rich (Sloan)')
plt.scatter(x10_wise[mask_c_agb], y10_wise[mask_c_agb], s=2, alpha=0.85, color='blue', marker='o', label='C-AGB (SAGE-spec)')
plt.scatter(x8_wise, y8_wise, s=2, alpha=0.85, color='red', marker='D', label='O-rich (Growengen)')
plt.scatter(x4_wise, y4_wise, s=2, alpha=0.85, color='red', marker='D', label='O-rich (Cioni)')
plt.scatter(x10_oagb_wise, y10_oagb_wise, s=2, alpha=0.85, color='red', marker='D', label='O-AGB (SAGE-spec)')
for class_name, (color, marker, mask) in plt_wise_classes.items():
	point_size = 30 if class_name in {'O-PAGB', 'O-PN'} else 2
	plot_label = class_name.replace('PAGB', 'post-AGB')
	plt.scatter(x10_wise[mask], y10_wise[mask], s=point_size, alpha=0.85, color=color, marker=marker, label=f'{plot_label} (SAGE-spec)')
plt.scatter(x1_wise, y1_wise, s=30, alpha=0.85, color='blue', marker='*', label='C-rich post-AGB')
plt.scatter(x10_wise[mask_c_pagb], y10_wise[mask_c_pagb], s=30, alpha=0.85, color='blue', marker='*', label='C-rich post-AGB (SAGE-spec)')
plt.scatter(x10_wise[mask_c_pn], y10_wise[mask_c_pn], s=30, alpha=0.85, color='skyblue', marker='^', label='C-PN (SAGE-spec)')
plt.scatter(x_i_wise, y_i_wise, s=2, alpha=0.6, color=cbf['gray'])
plt.scatter(x_i_wise[iso_co_above_1], y_i_wise[iso_co_above_1], s=4, alpha=0.8, color=cbf['black'], label='C/O > 1')
plt.scatter(x_i_wise[iso_co_below_1], y_i_wise[iso_co_below_1], s=4, alpha=0.8, color=cbf['gray'], label='C/O < 1')
plt.scatter(x21_wise, y21_wise, s=30, alpha=0.85, color='green', marker='*', label='target')
for i in range(len(target_names)):
	plt.text(x21_wise[i], y21_wise[i], target_names[i], fontsize=8, ha='left')

# Classification boundaries converted from IDL.
# c-rich box
#plt.plot([0.5, 2.0], [0.0, 0.0], color='gray', linestyle=':', linewidth=1.2)
#plt.plot([0.5, 0.5], [0.0, 1.0], color='gray', linestyle=':', linewidth=1.2)
#plt.plot([2.0, 10],  [0.0, 11], color='gray', linestyle=':', linewidth=1.2)
plt.plot([5.0, 10],  [6,   12], color='gray', linestyle=':', linewidth=1.2)

plt.plot([0.5, 5],  [5.7,   5.7], color='gray', linestyle=':', linewidth=1.2)

plt.text(3, 10, 'post-AGB')
#plt.plot(xi1, yi1, alpha=0.9, color='black', linewidth=1.5, label='1 Msun')
#plt.plot(xi2, yi2, alpha=0.9, color='black', linewidth=1.5)
#plt.plot(xi3, yi3, alpha=0.9, color='black', linewidth=1.5)
#plt.plot(xi4, yi4, alpha=0.9, color='black', linewidth=1.5)
#plt.plot(xi5, yi5, alpha=0.9, color='black', linewidth=1.5, label='5 Msun')
plt.xlabel('K - [12]')
plt.ylabel('K - [22]')
#plt.title('Color-Color Diagram')
#plt.grid(True, alpha=0.3)
plt.xlim(-2, 11)
plt.ylim(-2, 13)
plt.legend()
#plt.tight_layout()
plt.savefig('cc_diagram_WISE.png', dpi=300, bbox_inches='tight')
plt.show()

##### Figure for SAGE IRAC8 and MIPS24 colors

plt.figure(figsize=(9, 8))
#plt.scatter(x5, y5, s=0.7, alpha=0.85, color='black', marker='o', label='(Hi Mass)')
#plt.scatter(x7, y7, s=0.7, alpha=0.85, color='black', marker='o', label='(MIPS)')
plt.scatter(x6, y6, s=2, alpha=0.85, color='blue', marker='o', label='C-AGB (Kontizas)')
plt.scatter(x3, y3, s=2, alpha=0.85, color='blue', marker='o', label='C-AGB (ERO)')
plt.scatter(x2, y2, s=2, alpha=0.85, color='blue', marker='o', label='C-AGB (Sloan)')
plt.scatter(x10[mask_c_agb], y10[mask_c_agb], s=2, alpha=0.85, color='blue', marker='o', label='C-AGB (SAGE-spec)')
plt.scatter(x8, y8, s=2, alpha=0.85, color='red', marker='D', label='O-AGB (Growengen)')
plt.scatter(x4, y4, s=2, alpha=0.85, color='red', marker='D', label='O-AGB (Cioni)')
plt.scatter(x10[ tbl10_class == 'O-AGB' ], y10[ tbl10_class == 'O-AGB' ], s=2, alpha=0.85, color='red', marker='D', label='O-AGB (SAGE-spec)')
for class_name, (color, marker, mask) in plt_wise_classes.items():
	point_size = 30 if class_name in {'O-PAGB', 'O-PN'} else 2
	plot_label = class_name.replace('PAGB', 'post-AGB')
	plt.scatter(x10[mask], y10[mask], s=point_size, alpha=0.85, color=color, marker=marker, label=f'{plot_label} (SAGE-spec)')
plt.scatter(x1, y1, s=30, alpha=0.85, color='blue', marker='*', label='C post-AGB')
plt.scatter(x10[mask_c_pagb], y10[mask_c_pagb], s=30, alpha=0.85, color='blue', marker='*', label='C post-AGB (SAGE-spec)')
plt.scatter(x10[mask_c_pn], y10[mask_c_pn], s=30, alpha=0.85, color='skyblue', marker='^', label='C-PN (SAGE-spec)')
plt.scatter(x_i, y_i, s=2, alpha=0.6, color=cbf['gray'])
plt.scatter(x_i[iso_co_above_1], y_i[iso_co_above_1], s=4, alpha=0.8, color=cbf['black'], label='C/O > 1')
plt.scatter(x_i[iso_co_below_1], y_i[iso_co_below_1], s=4, alpha=0.8, color=cbf['gray'], label='C/O < 1')
plt.scatter(x21, y21, s=30, alpha=0.85, color='green', marker='*', label='target')
for i in range(len(target_names)):
	plt.text(x21[i], y21[i], target_names[i], fontsize=8, ha='left')
# c-rich box
plt.plot([0.5, 1.0], [0.5, 0.5], color='gray', linestyle=':', linewidth=1.2)
plt.plot([1.0, 10.0], [0.5, 11.5], color='gray', linestyle=':', linewidth=1.2)
plt.plot([0.5, 0.5], [0.5, 1.2], color='gray', linestyle=':', linewidth=1.2)
plt.plot([0.5, 1.0], [1.2, 2.2], color='gray', linestyle=':', linewidth=1.2)
plt.plot([1.0, 10.0], [2.2, 13.3], color='gray', linestyle=':', linewidth=1.2)

# o-rich box
plt.plot([0.5, 0.0], [1.0, 1.0], color='gray', linestyle=':', linewidth=1.2)
plt.plot([0.0, 0.0], [1.0, 2.0], color='gray', linestyle=':', linewidth=1.2)
plt.plot([0.0, 6.0], [2.0, 14.0], color='gray', linestyle=':', linewidth=1.2)

# O-rich AGB/pAGB lines
plt.plot([1.4, 3.1], [4.8, 4.8], color='gray', linestyle=':', linewidth=1.2)
plt.plot([3.0, 5.7], [8.0, 8.0], color='gray', linestyle=':', linewidth=1.2)
#plt.plot(xi1, yi1, alpha=0.9, color='black', linewidth=1.5, label='1 Msun')
#plt.plot(xi2, yi2, alpha=0.9, color='black', linewidth=1.5)
#plt.plot(xi3, yi3, alpha=0.9, color='black', linewidth=1.5)
#plt.plot(xi4, yi4, alpha=0.9, color='black', linewidth=1.5)
#plt.plot(xi5, yi5, alpha=0.9, color='black', linewidth=1.5, label='5 Msun')



plt.text(2, 1, '(a) C-AGB')
plt.text(1.4, 4.5, '(b) O-AGB')
plt.text(3, 7.6, '(c) O-AGB + O pAGB')
plt.text(5.7, 12.5, '(d) C pAGB +C PNe, YSOs')




plt.xlabel('K - [8.0]')
plt.ylabel('K - [24]')
#plt.title('Color-Color Diagram')
#plt.grid(True, alpha=0.3)
plt.xlim(-1, 10)
plt.ylim(-1, 13)
plt.legend()
#plt.tight_layout()
plt.savefig('cc_diagram_SAGE.png', dpi=300, bbox_inches='tight')
plt.show()
