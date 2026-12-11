#!/usr/bin/env python3
"""Reduce saved periodic waves to complex Fourier amplitudes and fit omega."""
import csv, hashlib, json, re, sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from nrfld_validation.io import read_athdf
from narechania_reference import RHO,STATES,C0,BN,K,modes

HERE=Path(__file__).resolve().parent
ROOT=Path('/home/kosuke/simulation/wor214_narechania_runs_20261211')

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def reduce(directory):
    setup=json.loads((directory/'setup.json').read_text())
    p,E=STATES[setup['case']];vel_unit=np.sqrt(p/RHO);magunit=np.sqrt(p)
    snapshots=sorted(directory.glob('narechania_wave.prim.*.athdf'))
    if len(snapshots)<3:raise ValueError(f'Need >2 snapshots: {directory}')
    times=[];fourier=[]
    for path in snapshots:
        d=read_athdf(path);x=np.asarray(d['x1v']);weight=np.exp(-2j*np.pi*x)
        fields=[('rho',1),('vel1',vel_unit/C0),('vel3',vel_unit/C0),
                ('vel2',vel_unit/C0),('Bcc3',magunit/BN),
                ('Bcc2',magunit/BN),('press',1),('Er',p/E)]
        f=[]
        for name,scale in fields:
            y=np.asarray(d[name]).mean(axis=(0,1))*scale
            f.append(2*np.mean((y-y.mean())*weight))
        times.append(float(d['Time']));fourier.append(f)
    times=np.array(times);fourier=np.array(fourier)
    A,w,V,ids=modes(p,E);s=w[ids[setup['mode']]];tunit=setup['time_unit_s']
    signal=2 if setup['mode']=='alfven' else 0
    a=fourier[:,signal];phase=np.unwrap(np.angle(a/a[0]))
    slope_amp,intercept_amp=np.polyfit(times,np.log(abs(a)),1)
    slope_phase,intercept_phase=np.polyfit(times,phase,1)
    gamma_meas=-slope_amp/tunit;omega_meas=-slope_phase/tunit
    eig=V[:,ids[setup['mode']]]/V[signal,ids[setup['mode']]]
    # Compare each saved Fourier vector after division by the measured density mode.
    vec_err=np.array([np.linalg.norm(v/v[signal]-eig)/np.linalg.norm(eig) for v in fourier])
    model=fourier[0,signal]*np.exp(s*tunit*times)
    residual=np.linalg.norm(a-model)/np.linalg.norm(model)
    hst=np.loadtxt(directory/'narechania_wave.hst',comments='#')
    total= hst[:,9]+hst[:,15]
    log=(directory/'run.log').read_text()
    statuses=re.findall(r'\[NR\] status=(\w+)',log)
    linear_res=np.array([float(x) for x in re.findall(r'\[LINEAR_FGMRES\].*?relative_residual=([0-9.eE+-]+)',log)])
    row={'case':setup['case'],'mode':setup['mode'],'nx':setup['nx'],'amplitude':setup['amplitude'],
         'dt_cap':setup['dt_cap'],'snapshots':len(times),'cycles':int(re.search(r'time=[^\n]+ cycle=(\d+)\s*\ntlim=',log).group(1)),
         'omega_theory_s':-s.imag,'omega_fit_s':omega_meas,'omega_relative_error':omega_meas/(-s.imag)-1,
         'phase_speed_theory_cm_s':-s.imag/K,'phase_speed_fit_cm_s':omega_meas/K,
         'phase_speed_relative_error':omega_meas/(-s.imag)-1,
         'gamma_theory_s':-s.real,'gamma_fit_s':gamma_meas,'gamma_relative_error':gamma_meas/(-s.real)-1 if -s.real>1e-15 else '',
         'mode_curve_relative_l2':residual,'eigenvector_relative_error_initial':vec_err[0],
         'eigenvector_relative_error_final':vec_err[-1],
         'mass_relative_drift':(hst[-1,2]-hst[0,2])/hst[0,2],
         'total_energy_relative_drift':(total[-1]-total[0])/total[0],
         'max_divB':max(hst[:,-1]),'nonconverged_newton':sum(s not in ('converged','dt_zero_initialization') for s in statuses),
         'max_fgmres_relative_residual':max(linear_res) if len(linear_res) else float('nan')}
    ts=directory/'fourier_timeseries.csv'
    with ts.open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['time_code','mode_amplitude','mode_phase_rad','mode_reference_amplitude','mode_reference_phase_rad','eigenvector_relative_error'])
        for i,t in enumerate(times):writer.writerow([t,abs(a[i]),phase[i],abs(model[i]),np.unwrap(np.angle(model/a[0]))[i],vec_err[i]])
    binary_sha=('3b6701f6226509fda94d00b633186c9a7592ed7990a7dc8cfc3a01be989d70d1'
                if setup['mode']=='alfven' else
                'b7f65a919e6f73e8f7a339c13deaa11afa1fe90441c70aa71d8a59ec0b6d03b8')
    pgen_sha=('e58266e463b4a57705335504d12dbfb1197ab25d13bc93f4dccba118784c968c'
              if setup['mode']=='alfven' else
              '1acc66a3cf52e7275520972c6a21ba24beb7f2ba8b2dc963acfbcb042d7d5928')
    if (directory/'binary.sha256').exists():
        binary_sha=(directory/'binary.sha256').read_text().split()[0]
    if (directory/'pgen.sha256').exists():
        pgen_sha=(directory/'pgen.sha256').read_text().split()[0]
    site='XD' if (directory/'slurm_job.txt').exists() else 'local'
    job_id=(re.search(r'JobId=(\d+)',(directory/'slurm_job.txt').read_text()).group(1)
            if site=='XD' else None)
    return row,{'directory':str(directory),'execution_site':site,'slurm_job_id':job_id,
                'binary_sha256':binary_sha,'pgen_sha256':pgen_sha,
                'input_sha256':digest(directory/'input'),
                'setup_sha256':digest(directory/'setup.json'),
                'run_log_sha256':digest(directory/'run.log'),
                'initial_hdf_sha256':digest(snapshots[0]),'final_hdf_sha256':digest(snapshots[-1])}

def main():
    rows=[];manifest=[]
    for directory in sorted(ROOT.glob('*')):
        if ((directory/'setup.json').exists() and (directory/'run.log').exists()
            and 'Terminating on time limit' in (directory/'run.log').read_text()
            and len(list(directory.glob('narechania_wave.prim.*.athdf')))>2):
            r,m=reduce(directory);rows.append(r);manifest.append(m)
    if rows:
        with (HERE/'wave_summary.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
        (HERE/'run_manifest.json').write_text(json.dumps({'fixed_solver_commit':'54494e9ee31c8abf87e2a7b9429748516383dd5d',
                                                         'fixed_solver_src_tree':'62db17d416cd7f2e733b134d95f939a7c33746cf',
                                                         'runs':manifest},indent=2))
        for r in rows:print(r['case'],r['mode'],r['nx'],'omega err',r['omega_relative_error'],'gamma err',r['gamma_relative_error'],'vec err',r['eigenvector_relative_error_initial'])

if __name__=='__main__':main()
