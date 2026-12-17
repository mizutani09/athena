from pathlib import Path
import re
root=Path('/work/mizutaniks/wor216_analytic_pulse_20261217')
old=Path('/work/mizutaniks/wor216_central_cube_20261213')
for case,n,smr,block in [('u32',32,False,8),('u40',40,False,8),('u64',64,False,16),('u80',80,False,16),('u128',128,False,16),('s32',32,True,8),('s64',64,True,16)]:
    base=old/('main_sharp_cube10_smr32_current' if smr else 'main_sharp_cube10_uniform64_uniform')/'input.used'
    s=base.read_text()
    replacements={'problem_id':f'analytic_gaussian_{case}', 'tlim':'0.003', 'nx1':str(n), 'nx2':str(n), 'nx3':str(n), 'fixed_flux_limiter':'true', 'const_opacity':'4.0', 'density_high':'1.0', 'density_cuboid':'false', 'erad_background':'1.0', 'erad_amplitude':'0.05', 'verification_fixed_dt':'0.00025'}
    for k,v in replacements.items():
        pattern=rf'(?m)^({k}\s*=\s*)[^\n]+'
        s,count=re.subn(pattern,lambda m:m.group(1)+v,s)
        assert count==(2 if k in ('nx1','nx2','nx3') else 1),(case,k,count)
    if True:
        parts=s.split('<meshblock>')
        assert len(parts)==2
        head,tail=parts
        tail=re.sub(r'(?m)^(nx[123]\s*=\s*)\d+',lambda m:m.group(1)+str(block),tail,count=3)
        s=head+'<meshblock>'+tail
    path=root/'inputs'/f'{case}.in'; path.parent.mkdir(exist_ok=True)
    path.write_text(s)
    print(case,path)
