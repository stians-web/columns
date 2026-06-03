# tolerance_processor.py - Full Script
import pandas as pd
import numpy as np
from pathlib import Path
DB_TOLERANCE = 10
TOL_B18_2 = {"B70N": {"T3_T2": 15.8, "T2_T1": 16.0, "T1_B": 14.3},"B75_B76": {"T3_T2": 12.8, "T2_T1": 12.8, "T1_B": 12.8}}
TOL_B18_1 = {"B70N": {"T3_B": None, "T2_B": 21.4, "T1_B": 14.3},"B75_B76": {"T3_B": 22.2, "T2_B": 18.1, "T1_B": 12.8}}
BUILDING_MAP = {"B75": "B75_B76", "B76": "B75_B76", "B70N": "B70N"}

def load_and_clean_data(theoretical_path, pointcloud_path):
    # Skip the descriptive line before the actual header
    theo = pd.read_csv(theoretical_path, sep=';', skiprows=1)
    pc = pd.read_csv(pointcloud_path, sep=';', skiprows=1)

    # Clean column names
    theo.columns = [str(c).strip().replace(' ', '_') for c in theo.columns]
    pc.columns = [str(c).strip().replace(' ', '_') for c in pc.columns]

    print("Theoretical columns:")
    print(theo.columns.tolist())
    print("Pointcloud columns:")
    print(pc.columns.tolist())

    # Remove duplicates
    theo = theo.drop_duplicates(subset=['Name', 'BBH_WBS_LVL5_Level'], keep='first')
    pc = pc.drop_duplicates(subset=['Name', 'BBH_WBS_LVL5_Level'], keep='first')

    return theo, pc

def assign_building_group(code): return BUILDING_MAP.get(code,None)

def merge_datasets(theo, pc):
    df = pd.merge(
        theo,
        pc,
        on=['Name', 'BBH_WBS_LVL5_Level'],
        how='inner',
        suffixes=('_theo', '_pc')
    )

    # Use building from theoretical file
    df['Tolerance_Group'] = df['BBH_WBS_LVL4_Building_theo'].apply(assign_building_group)

    return df[df['Tolerance_Group'].notna()].reset_index(drop=True)

def compute_basic_deviations(df):
    df['dX'] = df['Coordinates_X_bottom_[E]_pc'] - df['X_[E]_theo']
    df['dY'] = df['Coordinates_Y_bottom_[N]_pc'] - df['Y_[N]_theo']
    df['DB'] = np.sqrt(df['dX']**2 + df['dY']**2)
    df['dZ_bottom'] = df['Coordinates_Z_bottom_pc'] - df['Z_BOTTOM_theo']
    df['dZ_top'] = df['Coordinates_Z_top_pc'] - df['Z_TOP_theo']
    return df

def extract_column_id(name): return name if '-' not in name else '-'.join(name.split('-')[:-1])

def compute_B18_2(df):
    df['ColumnID'] = df['Name'].apply(extract_column_id)
    LEVEL_MAP = {"B75_B76": {"T3": "E04","T2": "E03","T1": "E02","B": "EKL"},"B70N": {"T3": "E01","T2": "E00","T1": "E00","B": "EKL"}}
    df[['T3_T2_Dev','T2_T1_Dev','T1_B_Dev']] = np.nan
    df[['T3_T2_OK','T2_T1_OK','T1_B_OK']] = False
    for col,g in df.groupby('ColumnID'):
        grp = g['Tolerance_Group'].iloc[0]; lv=LEVEL_MAP[grp]; tol=TOL_B18_2[grp]
        def get(l): return g[g['BBH_WBS_LVL5_Level']==l]
        def dev(u,l):
            if len(u)==0 or len(l)==0: return None
            return abs(float(u['Coordinates_Z_bottom_pc'])-float(l['Coordinates_Z_bottom_pc']) - (float(u['Z_BOTTOM_theo'])-float(l['Z_BOTTOM_theo'])))
        d32=dev(get(lv['T3']),get(lv['T2'])); d21=dev(get(lv['T2']),get(lv['T1'])); d1b=dev(get(lv['T1']),get(lv['B']))
        df.loc[g.index,'T3_T2_Dev']=d32; df.loc[g.index,'T2_T1_Dev']=d21; df.loc[g.index,'T1_B_Dev']=d1b
        df.loc[g.index,'T3_T2_OK']=(d32!=None and d32<=tol['T3_T2'])
        df.loc[g.index,'T2_T1_OK']=(d21!=None and d21<=tol['T2_T1'])
        df.loc[g.index,'T1_B_OK']=(d1b!=None and d1b<=tol['T1_B'])
    return df

def compute_B18_1(df):
    LEVEL_MAP = {"B75_B76": {"T3": "E04","T2": "E03","T1": "E02","B": "EKL"},"B70N": {"T3": "E01","T2": "E00","T1": "E00","B": "EKL"}}
    df[['T3_B_Dev','T2_B_Dev','T1_B_Dev']] = np.nan
    df[['T3_B_OK','T2_B_OK','T1_B_OK']] = None
    for col,g in df.groupby('ColumnID'):
        grp=g['Tolerance_Group'].iloc[0]; lv=LEVEL_MAP[grp]; tol=TOL_B18_1[grp]
        def get(l): return g[g['BBH_WBS_LVL5_Level']==l]
        def dev(u,l):
            if len(u)==0 or len(l)==0: return None
            return abs(float(u['Coordinates_Z_bottom_pc'])-float(l['Coordinates_Z_bottom_pc']) - (float(u['Z_BOTTOM_theo'])-float(l['Z_BOTTOM_theo'])))
        d3b=dev(get(lv['T3']),get(lv['B'])); d2b=dev(get(lv['T2']),get(lv['B'])); d1b=dev(get(lv['T1']),get(lv['B']))
        df.loc[g.index,'T3_B_Dev']=d3b; df.loc[g.index,'T2_B_Dev']=d2b; df.loc[g.index,'T1_B_Dev']=d1b
        df.loc[g.index,'T3_B_OK']=None if tol['T3_B'] is None else (d3b<=tol['T3_B'])
        df.loc[g.index,'T2_B_OK']=None if tol['T2_B'] is None else (d2b<=tol['T2_B'])
        df.loc[g.index,'T1_B_OK']=None if tol['T1_B'] is None else (d1b<=tol['T1_B'])
    return df

def style_boolean(v):
    if pd.isna(v): return 'background-color:#e0e0e0;'
    return 'background-color:#d4edda;' if v else 'background-color:#f8d7da;'

def style_db(v): return 'background-color:#d4edda;' if v <= DB_TOLERANCE else 'background-color:#f8d7da;'

def build_summary(df):
    fails=((~df['T3_T2_OK'].fillna(True))|(~df['T2_T1_OK'].fillna(True))|(~df['T1_B_OK'].fillna(True))|(~df['T3_B_OK'].fillna(True))|(~df['T2_B_OK'].fillna(True))|(~df['T1_B_OK'].fillna(True))|(df['DB']>DB_TOLERANCE)).sum()
    total=len(df); ok=total-fails
    return f"""
    <div style='padding:10px;background:#f5f5f5;margin-bottom:20px;'>
        <h3>Summary</h3>
        <p>Total: {total}</p>
        <p>OK: {ok}</p>
        <p style='color:#b30000;'>FAIL: {fails}</p>
    </div>
    """

def generate_dashboard(df, filename, title):
    summ=build_summary(df)
    sty=df.copy().style.set_table_styles([{ "selector":"th", "props":"background:#003366;color:white;position:sticky;top:0;" }])
    for col in ['T3_T2_OK','T2_T1_OK','T1_B_OK','T3_B_OK','T2_B_OK','T1_B_OK']:
        sty=sty.applymap(style_boolean, subset=[col])
    sty=sty.applymap(style_db, subset=['DB'])
    html=f"<html><body><h1>{title}</h1>{summ}{sty.to_html()}</body></html>"
    with open(filename,'w',encoding='utf-8') as f: f.write(html)

def generate_all_reports(df):
    generate_dashboard(df,'rapport_total.html','Total Report')
    generate_dashboard(df[df['Tolerance_Group']=='B75_B76'],'rapport_B75_B76.html','B75/B76 Report')
    generate_dashboard(df[df['Tolerance_Group']=='B70N'],'rapport_B70N.html','B70N Report')

def main():
    theo,pc=load_and_clean_data('TeoretiskV2.csv','PunktskyV2.csv')
    df=merge_datasets(theo,pc)
    df=compute_basic_deviations(df)
    df=compute_B18_2(df)
    df=compute_B18_1(df)
    generate_all_reports(df)
    print('Pipeline complete.')

if __name__=='__main__': main()
