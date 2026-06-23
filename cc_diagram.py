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
file2 = list_dir+ 'mcc.pos_1_2MASS_WISE.tbl'

file3a = list_dir+ 'ERO_2MASS.list'
file3b = list_dir+ 'ERO_WISE.list'
file4a = list_dir+ 'cioni_orich_2MASS.list'
file4b = list_dir+ 'cioni_orich_WISE.list'
file5a = list_dir+ 'himass_2MASS.dat'
file5b = list_dir+ 'himass_WISE.dat'
file6a = list_dir+ 'kontizas_2MASS.dat'
file6b = list_dir+ 'kontizas_WISE.dat'
file7a = list_dir+ 'sage_mips_2MASS.txt'
file7b = list_dir+ 'sage_mips_WISE.txt'
file8a = list_dir+ 'groenewgen/martin_2MASS.txt'
file8b = list_dir+ 'groenewgen/martin_WISE.txt'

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


def cross_match_catalogs(tbl_a, tbl_b, key='cntr_01'):
	"""Cross match two catalogs on a shared key."""
	if tbl_a is None or tbl_b is None:
		raise ValueError('Cannot cross match empty catalogs.')
	if key not in tbl_a.colnames or key not in tbl_b.colnames:
		print(
			f"Warning: falling back to row-wise merge because {key!r} is missing "
			f"from one catalog."
		)
		return merge_catalog_columns(tbl_a, tbl_b, key=key)
	return join(
		tbl_a,
		tbl_b,
		keys=key,
		join_type='inner',
		table_names=['2MASS', 'WISE'],
		uniq_col_name='{col_name}_{table_name}'
	)


def read_isochrone_with_header_line(path, header_line=14):
	"""Read an isochrone table where a specific file line contains column names."""
	return Table.read(
		path,
		format='ascii.commented_header',
		header_start=header_line - 1,
		data_start=header_line + 1
	)


# Read the text table into an Astropy Table.
tbl1 = read_catalog(file1)
tbl2 = read_catalog(file2)

tbl3a = read_catalog(file3a)
tbl3b = read_catalog(file3b)
tbl4a = read_catalog(file4a)
tbl4b = read_catalog(file4b)
tbl5a = read_catalog(file5a)
tbl5b = read_catalog(file5b, required=False)
tbl6a = read_catalog(file6a, required=False, format='ipac')
tbl6b = read_catalog(file6b, required=False, format='ipac')

tbl7a = read_catalog(file7a, required=False)
tbl7b = read_catalog(file7b, required=False)
tbl8a = read_catalog(file8a, required=False)
tbl8b = read_catalog(file8b, required=False)

# read the isochrone data into an Astropy Table.
tbl_isochrone1 = read_isochrone_with_header_line(file_isochrone1, header_line=14)

# Cross match catalogs using the shared counter key.
tbl3 = cross_match_catalogs(tbl3a, tbl3b)
tbl4 = cross_match_catalogs(tbl4a, tbl4b)
tbl5 = cross_match_catalogs(tbl5a, tbl5b)
tbl6 = cross_match_catalogs(tbl6a, tbl6b)
tbl7 = cross_match_catalogs(tbl7a, tbl7b)
tbl8 = cross_match_catalogs(tbl8a, tbl8b)

# Plot color-color diagram: (k_m - w2m) vs (k_m - w3m).
x1 = tbl1['k_m'] - tbl1['w3mpro']
y1 = tbl1['k_m'] - tbl1['w4mpro']

x2 = tbl2['k_m'] - tbl2['w3mpro']
y2 = tbl2['k_m'] - tbl2['w4mpro']

x3 = tbl3['k_m'] - tbl3['w3mpro']
y3 = tbl3['k_m'] - tbl3['w4mpro']

x4 = tbl4['k_m'] - tbl4['w3mpro']
y4 = tbl4['k_m'] - tbl4['w4mpro']
x5 = tbl5['k_m'] - tbl5['w3mpro']
y5 = tbl5['k_m'] - tbl5['w4mpro']
x6 = tbl6['k_m'] - tbl6['w3mpro']
y6 = tbl6['k_m'] - tbl6['w4mpro']
x7 = tbl7['k_m'] - tbl7['w3mpro']
y7 = tbl7['k_m'] - tbl7['w4mpro']
x8 = tbl8['k_m'] - tbl8['w3mpro']
y8 = tbl8['k_m'] - tbl8['w4mpro']


# Filter isochrone data by initial mass (Mini)
iso1 = tbl_isochrone1[tbl_isochrone1['Mini'] == 0.9886363149]
iso2 = tbl_isochrone1[tbl_isochrone1['Mini'] == 2.000]
iso3 = tbl_isochrone1[tbl_isochrone1['Mini'] == 2.7791669369]
iso4 = tbl_isochrone1[tbl_isochrone1['Mini'] == 4.001]
iso5 = tbl_isochrone1[tbl_isochrone1['Mini'] == 4.7092885971]

# Extract the corresponding color indices
x_i = tbl_isochrone1['Ksmag'] - tbl_isochrone1['W2mag']
y_i = tbl_isochrone1['Ksmag'] - tbl_isochrone1['W3mag']

iso_co_above_1 = tbl_isochrone1['C_O'] >= 1
iso_co_below_1 = tbl_isochrone1['C_O'] < 1

# Extract rows with x_i > 4
mask_x_i_gt4 = x_i > 4
tbl_isochrone_x_i_gt4 = tbl_isochrone1[mask_x_i_gt4]
x_i_gt4 = x_i[mask_x_i_gt4]
y_i_gt4 = y_i[mask_x_i_gt4]

xi1 = iso1['Ksmag'] - iso1['W2mag']
yi1 = iso1['Ksmag'] - iso1['W3mag']
xi2 = iso2['Ksmag'] - iso2['W2mag']
yi2 = iso2['Ksmag'] - iso2['W3mag']
xi3 = iso3['Ksmag'] - iso3['W2mag']
yi3 = iso3['Ksmag'] - iso3['W3mag']
xi4 = iso4['Ksmag'] - iso4['W2mag']
yi4 = iso4['Ksmag'] - iso4['W3mag']
xi5 = iso5['Ksmag'] - iso5['W2mag']
yi5 = iso5['Ksmag'] - iso5['W3mag']
iso1_co_above_1 = iso1['C_O'] >= 1
iso2_co_below_1 = iso2['C_O'] < 1
iso2_co_above_1 = iso2['C_O'] >= 1
iso3_co_below_1 = iso3['C_O'] < 1
iso3_co_above_1 = iso3['C_O'] >= 1
iso4_co_below_1 = iso4['C_O'] < 1
iso4_co_above_1 = iso4['C_O'] >= 1
iso5_co_below_1 = iso5['C_O'] < 1
iso5_co_above_1 = iso5['C_O'] >= 1






plt.figure(figsize=(6, 5))
plt.scatter(x5, y5, s=3, alpha=0.8, color='black', label='C-rich? (Hi Mass)')
plt.scatter(x7, y7, s=3, alpha=0.8, color='black', label='C-rich? (MIPS)')
plt.scatter(x6, y6, s=10, alpha=0.8, color='blue', label='C-rich (Kontizas)')
plt.scatter(x3, y3, s=10, alpha=0.8, color='blue', label='C-rich (ERO)')
plt.scatter(x8, y8, s=10, alpha=0.8, color='red', label='O-rich (Growengen)')
plt.scatter(x4, y4, s=10, alpha=0.8, color='red', label='O-rich (Cioni)')
plt.scatter(x1, y1, s=10, alpha=0.8, color='green', label='post-AGB')
plt.scatter(x2, y2, s=10, alpha=0.8, color='green', label='post-AGB')
plt.scatter(x_i, y_i, s=2, alpha=0.8, color='black')
plt.scatter(x_i[iso_co_above_1], y_i[iso_co_above_1], s=2, alpha=0.8, color='black', label='C/O > 1')
plt.scatter(x_i[iso_co_below_1], y_i[iso_co_below_1], s=2, alpha=0.8, color='gray', label='C/O < 1')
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
plt.ylim(-2, 17.5)
plt.legend()
#plt.tight_layout()
plt.savefig('cc_diagram.png', dpi=300, bbox_inches='tight')
plt.show()

