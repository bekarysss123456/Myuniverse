#!/usr/bin/env python3
"""My Universe, Earth 4K: daily live data (wind, ocean currents, tropical cyclones).

Writes e4l/e4l.json in the same format as E4LD.WIND / E4LD.CUR / E4LD.TC in the app.
Sources (all public, no account):
  - Wind 10 m: NOAA NCEP GFS 1.0 deg analysis (f000), NOMADS grib filter. US Government work.
  - Currents: HYCOM ESPC-D-V02 surface u/v, ncss.hycom.org. DoD Distribution A
    (approved for public release, unlimited distribution).
  - Cyclones: NOAA NCEI IBTrACS v04r01 last3years CSV (provisional), last 60 days.
If one source fails, the previous value of that part is kept.
"""
import base64, csv, datetime as dt, io, json, os, sys, urllib.request

OUT = os.path.join(os.path.dirname(__file__), '..', 'e4l', 'e4l.json')
UA = {'User-Agent': 'MyUniverse-e4l/1.0'}


def get(url, timeout=300):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def pack(u, v, sc):
    """int8 pairs (u,v) row-major, value*sc = m/s, -128 = no data."""
    import numpy as np
    a = np.full(u.shape + (2,), -128, np.int8)
    ok = np.isfinite(u) & np.isfinite(v)
    a[..., 0][ok] = np.clip(np.round(u[ok] / sc), -127, 127)
    a[..., 1][ok] = np.clip(np.round(v[ok] / sc), -127, 127)
    return base64.b64encode(a.tobytes()).decode()


def wind():
    import numpy as np, pygrib
    now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    for back in range(0, 48, 6):
        t = now - dt.timedelta(hours=back + 4)  # analysis appears ~4 h after cycle
        t = t.replace(hour=t.hour // 6 * 6, minute=0, second=0, microsecond=0)
        d, h = t.strftime('%Y%m%d'), t.strftime('%H')
        url = ('https://nomads.ncep.noaa.gov/cgi-bin/filter_gfs_1p00.pl?dir=%2Fgfs.' + d + '%2F' + h +
               '%2Fatmos&file=gfs.t' + h + 'z.pgrb2.1p00.f000&var_UGRD=on&var_VGRD=on&lev_10_m_above_ground=on')
        try:
            b = get(url, 120)
        except Exception:
            continue
        if b[:4] != b'GRIB':
            continue
        open('/tmp/w.grb', 'wb').write(b)
        g = pygrib.open('/tmp/w.grb')
        U = V = None
        for m in g:
            if m.shortName == '10u': U = m.values.astype('f4')
            if m.shortName == '10v': V = m.values.astype('f4')
        if U is None or V is None or U.shape != (181, 360):
            continue
        F = {'w': 360, 'h': 181, 'lat0': 90, 'dlat': -1, 'lon0': 0, 'dlon': 1, 'sc': 0.5, 'd': pack(U, V, 0.5)}
        return F, t.strftime('%Y-%m-%dT%H:00:00Z')
    raise RuntimeError('GFS not found')


def currents():
    import numpy as np, netCDF4
    url = ('https://ncss.hycom.org/thredds/ncss/grid/FMRC_ESPC-D-V02_uv3z/FMRC_ESPC-D-V02_uv3z_best.ncd'
           '?var=water_u&var=water_v&vertCoord=0&time=present&horizStride=6&accept=netcdf4')
    open('/tmp/c.nc', 'wb').write(get(url, 600))
    d = netCDF4.Dataset('/tmp/c.nc')
    lat = np.array(d['lat'][:]); lon = np.array(d['lon'][:]) % 360
    u = np.ma.filled(d['water_u'][0, 0], np.nan).astype('f4')
    v = np.ma.filled(d['water_v'][0, 0], np.nan).astype('f4')
    t = d['time']; tt = netCDF4.num2date(t[0], t.units)
    # app grid: 720 x 340, lat 89.5 .. -80 step -0.5, lon 0 .. 359.5 step 0.5 (nearest point)
    LA = 89.5 - 0.5 * np.arange(340); LO = 0.5 * np.arange(720)
    iy = np.abs(lat[None, :] - LA[:, None]).argmin(1)
    o = np.argsort(lon); lo = lon[o]
    ix = o[np.clip(np.searchsorted(lo, LO), 0, len(lo) - 1)]
    U = u[iy][:, ix]; V = v[iy][:, ix]
    F = {'w': 720, 'h': 340, 'lat0': 89.5, 'dlat': -0.5, 'lon0': 0, 'dlon': 0.5, 'sc': 0.02, 'd': pack(U, V, 0.02)}
    return F, '%04d-%02d-%02dT%02d:00:00Z' % (tt.year, tt.month, tt.day, tt.hour)


def cyclones(days=60):
    url = ('https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/'
           'v04r01/access/csv/ibtracs.last3years.list.v04r01.csv')
    rows = list(csv.reader(io.StringIO(get(url, 600).decode('utf-8', 'replace'))))
    H = rows[0]; c = {k: H.index(k) for k in ('SID', 'BASIN', 'NAME', 'ISO_TIME', 'LAT', 'LON', 'USA_WIND', 'USA_PRES')}
    last = max(r[c['ISO_TIME']] for r in rows[2:] if r[c['ISO_TIME']].strip())
    t0 = (dt.datetime.strptime(last[:10], '%Y-%m-%d') - dt.timedelta(days=days)).strftime('%Y-%m-%d')
    S = {}
    for r in rows[2:]:
        tm = r[c['ISO_TIME']]
        if tm[:10] < t0 or tm[14:16] != '00' or int(tm[11:13]) % 6: continue
        try:
            w = int(r[c['USA_WIND']]); la = float(r[c['LAT']]); lo = float(r[c['LON']])
        except ValueError:
            continue
        try: p = int(r[c['USA_PRES']])
        except ValueError: p = 0
        lo = (lo + 180) % 360 - 180
        s = S.setdefault(r[c['SID']], [(r[c['NAME']].strip() if r[c['NAME']].strip() not in ('NOT_NAMED', '') else 'UNNAMED'), r[c['BASIN']], []])
        s[2].append([round(lo, 1), round(la, 1), w, p, tm[:13]])
    TC = [s for s in S.values() if len(s[2]) >= 2]
    TC.sort(key=lambda s: s[2][0][4])
    return TC, t0, last[:13]


def main():
    old = {}
    if os.path.exists(OUT):
        try: old = json.load(open(OUT))
        except Exception: old = {}
    out = dict(old); ok = []
    for name, fn in (('wind', wind), ('cur', currents)):
        try:
            F, T = fn(); out[name.upper() if name == 'wind' else 'CUR'] = F; out[name + 'T'] = T; ok.append(name)
        except Exception as e:
            print(name, 'FAILED', e, file=sys.stderr)
    try:
        TC, t0, last = cyclones(); out['TC'] = TC; out['tc0'] = t0; out['tclast'] = last; ok.append('tc')
    except Exception as e:
        print('tc FAILED', e, file=sys.stderr)
    if not ok:
        sys.exit(1)
    out['v'] = 1; out['made'] = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None).strftime('%Y-%m-%dT%H:%MZ')
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, 'w'), separators=(',', ':'))
    print('ok', ok, os.path.getsize(OUT), 'bytes')


if __name__ == '__main__':
    main()
