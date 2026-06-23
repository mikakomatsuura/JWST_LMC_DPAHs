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


def merge_catalog_columns(tbl_a, tbl_b, key='cntr_01'):
	merged = tbl_a.copy()
	for column_name in tbl_b.colnames:
		if column_name == key or column_name in merged.colnames:
			continue
		merged[column_name] = tbl_b[column_name]
	return merged


def cross_match_catalogs(tbl_a, tbl_b, *additional_tables, key='cntr_01'):
	"""Cross match two or more catalogs on a shared key."""
	result = tbl_a
	for tbl in (tbl_b, *additional_tables):
		if result is None or tbl is None:
			raise ValueError('Cannot cross match empty catalogs.')
		if key not in result.colnames or key not in tbl.colnames:
			print(
				f"Warning: falling back to row-wise merge because {key!r} is missing "
				f"from one catalog."
			)
			result = merge_catalog_columns(result, tbl, key=key)
		else:
			result = join(
				result,
				tbl,
				keys=key,
				join_type='inner',
				uniq_col_name='{col_name}_{table_name}'
			)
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

tbl2_sage = cross_match_catalogs(tbl2a, tbl2c, tbl2d)
tbl3 = cross_match_catalogs(tbl3a, tbl3c, tbl3d)
tbl4 = cross_match_catalogs(tbl4a, tbl4c, tbl4d)
tbl5 = cross_match_catalogs(tbl5a, tbl5c, tbl5d)
tbl6 = cross_match_catalogs(tbl6a, tbl6c, tbl6d)
tbl7 = cross_match_catalogs(tbl7a, tbl7c, tbl7d)
tbl8 = cross_match_catalogs(tbl8a, tbl8c, tbl8d)

tbl1_sage = cross_match_catalogs(tbl1a, tbl1c, tbl1d)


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

# IRAC8/MIPS24 colors used for plotting.
x1 = tbl1_sage['k_m'] - tbl1_sage['mag8_0']
y1 = tbl1_sage['k_m'] - tbl1_sage['mag24']

x2 = tbl2_sage['k_m'] - tbl2_sage['mag8_0']
y2 = tbl2_sage['k_m'] - tbl2_sage['mag24']

x3 = tbl3['k_m'] - tbl3['mag8_0']
y3 = tbl3['k_m'] - tbl3['mag24']

x4 = tbl4['k_m'] - tbl4['mag8_0']
y4 = tbl4['k_m'] - tbl4['mag24']
x5 = tbl5['k_m'] - tbl5['mag8_0']
y5 = tbl5['k_m'] - tbl5['mag24']
x6 = tbl6['k_m'] - tbl6['mag8_0']
y6 = tbl6['k_m'] - tbl6['mag24']
x7 = tbl7['k_m'] - tbl7['mag8_0']
y7 = tbl7['k_m'] - tbl7['mag24']
x8 = tbl8['k_m'] - tbl8['mag8_0']
y8 = tbl8['k_m'] - tbl8['mag24']


# Filter isochrone data by initial mass (Mini)
iso1 = tbl_isochrone1[tbl_isochrone1['Mini'] == 0.9886363149]
iso2 = tbl_isochrone1[tbl_isochrone1['Mini'] == 2.000]
iso3 = tbl_isochrone1[tbl_isochrone1['Mini'] == 2.7791669369]
iso4 = tbl_isochrone1[tbl_isochrone1['Mini'] == 4.001]
iso5 = tbl_isochrone1[tbl_isochrone1['Mini'] == 4.7092885971]

# Extract the corresponding color indices
x_i_wise = tbl_isochrone1['Ksmag'] - tbl_isochrone1['W2mag']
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

plt.figure(figsize=(6, 5))
#plt.scatter(x5_wise, y5_wise, s=2, alpha=0.85, color='blue', marker='o', label='C-rich? (Hi Mass)')
#plt.scatter(x7_wise, y7_wise, s=2, alpha=0.85, color='blue', marker='o', label='C-rich? (MIPS)')
plt.scatter(x6_wise, y6_wise, s=2, alpha=0.85, color='blue', marker='o', label='C-rich (Kontizas)')
plt.scatter(x3_wise, y3_wise, s=2, alpha=0.85, color='blue', marker='o', label='C-rich (ERO)')
plt.scatter(x2_wise, y2_wise, s=2, alpha=0.85, color='blue', marker='o', label='C-rich (Sloan)')
plt.scatter(x8_wise, y8_wise, s=2, alpha=0.85, color='red', marker='D', label='O-rich (Growengen)')
plt.scatter(x4_wise, y4_wise, s=2, alpha=0.85, color='red', marker='D', label='O-rich (Cioni)')
plt.scatter(x1_wise, y1_wise, s=30, alpha=0.85, color=cbf['orange'], marker='*', label='C-rich post-AGB')
plt.scatter(x_i_wise, y_i_wise, s=2, alpha=0.6, color=cbf['gray'])
plt.scatter(x_i_wise[iso_co_above_1], y_i_wise[iso_co_above_1], s=4, alpha=0.8, color=cbf['black'], label='C/O > 1')
plt.scatter(x_i_wise[iso_co_below_1], y_i_wise[iso_co_below_1], s=4, alpha=0.8, color=cbf['gray'], label='C/O < 1')
#plt.plot(xi1, yi1, alpha=0.9, color='black', linewidth=1.5, label='1 Msun')
#plt.plot(xi2, yi2, alpha=0.9, color='black', linewidth=1.5)
#plt.plot(xi3, yi3, alpha=0.9, color='black', linewidth=1.5)
#plt.plot(xi4, yi4, alpha=0.9, color='black', linewidth=1.5)
#plt.plot(xi5, yi5, alpha=0.9, color='black', linewidth=1.5, label='5 Msun')
plt.xlabel('K - [12]')
plt.ylabel('K - [22]')
#plt.title('Color-Color Diagram')
#plt.grid(True, alpha=0.3)
plt.xlim(-2, 14)
plt.ylim(-2, 15)
plt.legend()
#plt.tight_layout()
plt.savefig('cc_diagram_WISE.png', dpi=300, bbox_inches='tight')
plt.show()

##### Figure for SAGE IRAC8 and MIPS24 colors

plt.figure(figsize=(6, 5))
#plt.scatter(x5, y5, s=2, alpha=0.85, color='blue', marker='o', label='C-rich? (Hi Mass)')
#plt.scatter(x7, y7, s=2, alpha=0.85, color='blue', marker='o', label='C-rich? (MIPS)')
plt.scatter(x6, y6, s=2, alpha=0.85, color='blue', marker='o', label='C-rich (Kontizas)')
plt.scatter(x3, y3, s=2, alpha=0.85, color='blue', marker='o', label='C-rich (ERO)')
plt.scatter(x2, y2, s=2, alpha=0.85, color='blue', marker='o', label='C-rich (Sloan)')
plt.scatter(x8, y8, s=2, alpha=0.85, color='red', marker='D', label='O-rich (Growengen)')
plt.scatter(x4, y4, s=2, alpha=0.85, color='red', marker='D', label='O-rich (Cioni)')
plt.scatter(x1, y1, s=30, alpha=0.85, color=cbf['orange'], marker='*', label='C-rich post-AGB')
plt.scatter(x_i, y_i, s=2, alpha=0.6, color=cbf['gray'])
plt.scatter(x_i[iso_co_above_1], y_i[iso_co_above_1], s=4, alpha=0.8, color=cbf['black'], label='C/O > 1')
plt.scatter(x_i[iso_co_below_1], y_i[iso_co_below_1], s=4, alpha=0.8, color=cbf['gray'], label='C/O < 1')
#plt.plot(xi1, yi1, alpha=0.9, color='black', linewidth=1.5, label='1 Msun')
#plt.plot(xi2, yi2, alpha=0.9, color='black', linewidth=1.5)
#plt.plot(xi3, yi3, alpha=0.9, color='black', linewidth=1.5)
#plt.plot(xi4, yi4, alpha=0.9, color='black', linewidth=1.5)
#plt.plot(xi5, yi5, alpha=0.9, color='black', linewidth=1.5, label='5 Msun')
plt.xlabel('K - [8.0]')
plt.ylabel('K - [24]')
#plt.title('Color-Color Diagram')
#plt.grid(True, alpha=0.3)
plt.xlim(-2, 10)
plt.ylim(-2, 14)
plt.legend()
#plt.tight_layout()
plt.savefig('cc_diagram_SAGE.png', dpi=300, bbox_inches='tight')
plt.show()
