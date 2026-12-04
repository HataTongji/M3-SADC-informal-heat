// M3 Google Earth Engine exports (Landsat 8/9 LST series 2014-2025, 2025 predictors, MODIS, ERA5-Land) for JNB, WDH, GBE, MPM.
// MODIS QC: relaxed rule used for the final exports (LST produced, average LST error <= 2 K).
// City boundary assets: replace the asset paths below with your own uploads of the four boundary polygons.
// ===== M3 GEE: ONE RUN = ONE PRODUCT FOR ALL 4 CITIES, CHAINED STEPS =====
// Console order: [1] PREVIOUS STEP check -> [2] per-city checks -> [3] HANDOFF (what the next step uses).
// Each STEP also exports a manifest CSV (M3_manifest_STEPn.csv) that the Jupyter check reads.
var STEP = 1;              // 1 = LST series (+ L8-only check), 2 = NDVI series, 3 = 2025 predictors, 4 = scene/ERA5 table
var WITH_L8ONLY = true;    // STEP 1 only: also export the Landsat-8-only LST series (sensor-mix sensitivity)
var CITIES = ['WDH', 'GBE', 'MPM', 'JNB'];
var FORCE = false;         // true = create tasks even if the previous step's tasks have not all SUCCEEDED

// ---------- settings (do not change) ----------
var P = 'projects/my-project-lst-515410/assets/';
var SRC = {JNB: 'Johannesburg', WDH: 'Windhoek', GBE: 'Gaborone_city', MPM: 'Maputo_city'};
var CRS = {JNB: 'EPSG:32735', WDH: 'EPSG:32733', GBE: 'EPSG:32735', MPM: 'EPSG:32736'};
var BUFFER_M = 15000, FOLDER = 'M3_GEE', Y0 = 2014, Y1 = 2025;
var D0 = '2024-10-01', D1 = '2025-04-01';
function aoiOf(c) { return ee.FeatureCollection(P + SRC[c]).union(1).geometry(); }
function ext(a, b) { var o = {}, k; for (k in a) o[k] = a[k]; for (k in b) o[k] = b[k]; return o; }
function season(y) { return [ee.Date.fromYMD(y - 1, 10, 1), ee.Date.fromYMD(y, 4, 1)]; }
function stats(img, geom) {
  return img.reduceRegion({reducer: ee.Reducer.mean().combine(ee.Reducer.minMax(), '', true),
    geometry: geom, scale: 90, bestEffort: true, tileScale: 4});
}

// ---------- Landsat 8/9 C2 L2 (audit fixes F1-F5) ----------
function maskL(img) {
  var qa = img.select('QA_PIXEL');
  var clear = qa.bitwiseAnd(1 << 1).eq(0)          // dilated cloud
    .and(qa.bitwiseAnd(1 << 2).eq(0))               // cirrus
    .and(qa.bitwiseAnd(1 << 3).eq(0))               // cloud
    .and(qa.bitwiseAnd(1 << 4).eq(0))               // cloud shadow
    .and(qa.bitwiseAnd(1 << 5).eq(0));              // snow
  var sr = img.select('SR_B[2-7]').multiply(0.0000275).add(-0.2);
  var lst = img.select('ST_B10').multiply(0.00341802).add(149).subtract(273.15).rename('LST');
  var plaus = lst.gte(0).and(lst.lte(75));
  return sr.addBands(lst).updateMask(clear).updateMask(plaus).updateMask(img.select('QA_RADSAT').eq(0))
    .copyProperties(img, ['system:time_start', 'CLOUD_COVER']);
}
function addIdx(i) {
  return i.addBands([
    i.normalizedDifference(['SR_B5', 'SR_B4']).rename('NDVI'),
    i.normalizedDifference(['SR_B6', 'SR_B5']).rename('NDBI'),
    i.normalizedDifference(['SR_B3', 'SR_B6']).rename('MNDWI'),
    i.expression('(0.356*b2 + 0.130*b4 + 0.373*b5 + 0.085*b6 + 0.072*b7 - 0.0018) / 1.016', {
      b2: i.select('SR_B2'), b4: i.select('SR_B4'), b5: i.select('SR_B5'),
      b6: i.select('SR_B6'), b7: i.select('SR_B7')}).rename('ALBEDO')]);
}
var L8 = ee.ImageCollection('LANDSAT/LC08/C02/T1_L2').filter(ee.Filter.lt('CLOUD_COVER', 60));
var L89 = L8.merge(ee.ImageCollection('LANDSAT/LC09/C02/T1_L2').filter(ee.Filter.lt('CLOUD_COVER', 60)));
var VIS_LST = {min: 25, max: 50, palette: ['313695', '74add1', 'ffffbf', 'f46d43', 'a50026']};

Map.setOptions('SATELLITE');
print('=== STEP ' + STEP + ' for ' + CITIES.join(', ') + ' ===');

// ---------- STEP 1: LST series ----------
function lstSeries(c, raw, tag) {
  var aoi = aoiOf(c), region = aoi.buffer(BUFFER_M).bounds(), col = raw.filterBounds(region).map(maskL);
  var lstB = [], cntB = [], rows = [];
  for (var y = Y0; y <= Y1; y++) {
    var d = season(y), s = col.filterDate(d[0], d[1]);
    var l = s.select('LST').median().rename('LST_' + y), n = s.select('LST').count().rename('N_' + y);
    lstB.push(l); cntB.push(n);
    var st = stats(l.addBands(n), aoi);
    rows.push(ee.Feature(null, {season: y, n_scenes: raw.filterBounds(region).filterDate(d[0], d[1]).size(),
      LST_mean: st.get('LST_' + y + '_mean'), LST_min: st.get('LST_' + y + '_min'),
      LST_max: st.get('LST_' + y + '_max'), clear_obs_mean: st.get('N_' + y + '_mean')}));
  }
  var img = ee.Image.cat(lstB).multiply(100).round().addBands(ee.Image.cat(cntB).unmask(0)).toInt16();
  var T = ee.FeatureCollection(rows);
  print(c + tag + ' | CHECK 1 (n_scenes > 0; LST_mean 25-50 C; clear_obs_mean >= 3)', T);
  print(ui.Chart.feature.byFeature(T, 'season', ['LST_mean', 'LST_min', 'LST_max'])
    .setOptions({title: c + tag + ' warm-season LST (degC)', hAxis: {format: '####'}}));
  if (tag === '') Map.addLayer(img.select('LST_2025').divide(100), VIS_LST, c + ' LST 2025');
  if (MAKE_TASKS) Export.image.toDrive({image: img, description: 'M3_' + c + '_LST_series' + tag,
    fileNamePrefix: 'M3_' + c + '_LST_series' + tag, crs: CRS[c], scale: 30, region: region,
    folder: FOLDER, maxPixels: 1e13, formatOptions: {noData: -32768}});
  return T.map(function (f) { return f.set({step: 1, city: c, product: 'LST_series' + tag,
    file: 'M3_' + c + '_LST_series' + tag + '.tif', crs: CRS[c], n_bands: 24}); });
}

// ---------- STEP 2: NDVI series ----------
function ndviSeries(c) {
  var aoi = aoiOf(c), region = aoi.buffer(BUFFER_M).bounds(), col = L89.filterBounds(region).map(maskL);
  var ndB = [], rows = [];
  for (var y = Y0; y <= Y1; y++) {
    var d = season(y);
    var nd = col.filterDate(d[0], d[1]).map(addIdx).select('NDVI').median().rename('NDVI_' + y);
    ndB.push(nd);
    rows.push(ee.Feature(null, {season: y, NDVI_mean: stats(nd, aoi).get('NDVI_' + y + '_mean')}));
  }
  var img = ee.Image.cat(ndB).multiply(10000).round().toInt16();
  var T = ee.FeatureCollection(rows);
  print(c + ' | CHECK 1 (NDVI_mean ~0.1-0.5)', T);
  print(ui.Chart.feature.byFeature(T, 'season', ['NDVI_mean']).setOptions({title: c + ' warm-season NDVI', hAxis: {format: '####'}}));
  Map.addLayer(img.select('NDVI_2025').divide(10000), {min: 0, max: 0.7, palette: ['brown', 'yellow', 'green']}, c + ' NDVI 2025');
  if (MAKE_TASKS) Export.image.toDrive({image: img, description: 'M3_' + c + '_NDVI_series', fileNamePrefix: 'M3_' + c + '_NDVI_series',
    crs: CRS[c], scale: 30, region: region, folder: FOLDER, maxPixels: 1e13, formatOptions: {noData: -32768}});
  return T.map(function (f) { return f.set({step: 2, city: c, product: 'NDVI_series',
    file: 'M3_' + c + '_NDVI_series.tif', crs: CRS[c], n_bands: 12}); });
}

// ---------- STEP 3: 2025 predictors + masks (audit fix F6: Cloud Score+) ----------
function predictors(c) {
  var aoi = aoiOf(c), crs = CRS[c], region = aoi.buffer(BUFFER_M).bounds(), col = L89.filterBounds(region).map(maskL);
  var L25 = col.filterDate(D0, D1).map(addIdx).select(['NDVI', 'NDBI', 'MNDWI', 'ALBEDO'])
    .median().rename(['L_NDVI', 'L_NDBI', 'L_MNDWI', 'L_ALBEDO']);
  var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(region).filterDate(D0, D1)
    .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 15))
    .linkCollection(ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED'), ['cs_cdf']);
  var s2m = s2.map(function (i) {
    var scl = i.select('SCL');
    var ok = scl.neq(3).and(scl.neq(8)).and(scl.neq(9)).and(scl.neq(10)).and(scl.neq(11))
      .and(i.select('cs_cdf').gte(0.6));
    return i.select(['B2', 'B3', 'B4', 'B8', 'B11']).divide(10000).updateMask(ok);
  }).median();
  var S2 = ee.Image.cat([
    s2m.normalizedDifference(['B8', 'B4']).rename('S2_NDVI'),
    s2m.normalizedDifference(['B11', 'B8']).rename('S2_NDBI'),
    s2m.normalizedDifference(['B3', 'B11']).rename('S2_MNDWI'),
    s2m.expression('((s+r)-(n+b))/((s+r)+(n+b))', {s: s2m.select('B11'), r: s2m.select('B4'),
      n: s2m.select('B8'), b: s2m.select('B2')}).rename('S2_BSI')])
    .setDefaultProjection({crs: crs, scale: 10}).reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 1024});
  var dw = ee.ImageCollection('GOOGLE/DYNAMICWORLD/V1').filterBounds(region).filterDate(D0, D1);
  var DWp = dw.select(['water', 'trees', 'grass', 'crops', 'shrub_and_scrub', 'built', 'bare']).mean()
    .rename(['DW_water', 'DW_trees', 'DW_grass', 'DW_crops', 'DW_shrub', 'DW_built', 'DW_bare'])
    .setDefaultProjection({crs: crs, scale: 10}).reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 1024});
  var DWl = dw.select('label').mode().rename('DW_label');
  var dem = ee.Image('USGS/SRTMGL1_003');
  var TOPO = dem.rename('ELEV').addBands(ee.Terrain.slope(dem).rename('SLOPE'));
  var JRC = ee.Image('JRC/GSW1_4/GlobalSurfaceWater').select('occurrence').unmask(0).rename('JRC_OCC');
  var POP = ee.Image('JRC/GHSL/P2023A/GHS_POP/2025').select('population_count').multiply(0.09).rename('POP_per30m');
  function modis(id, tag) {
    return ee.ImageCollection(id).filterDate(D0, D1).map(function (i) {
      var dy = i.select('LST_Day_1km').updateMask(i.select('QC_Day').bitwiseAnd(3).lte(1).and(i.select('QC_Day').rightShift(6).bitwiseAnd(3).lte(1)));
      var nt = i.select('LST_Night_1km').updateMask(i.select('QC_Night').bitwiseAnd(3).lte(1).and(i.select('QC_Night').rightShift(6).bitwiseAnd(3).lte(1)));
      return dy.addBands(nt).multiply(0.02).subtract(273.15).rename([tag + '_DAY', tag + '_NIGHT']);
    }).mean();
  }
  var MOD = modis('MODIS/061/MOD11A1', 'MOD').addBands(modis('MODIS/061/MYD11A1', 'MYD'));
  var pred = ee.Image.cat([L25, S2, DWp, DWl, TOPO, JRC, POP, MOD]).toFloat();
  print(c + ' | S2 scenes (>10):', s2.size(), 'DW images (>10):', dw.size(), 'bands (24):', pred.bandNames().size());
  print(c + ' | CHECK band mean/min/max (no nulls)', stats(pred, aoi));
  Map.addLayer(pred.select('DW_built'), {min: 0, max: 1, palette: ['black', 'red']}, c + ' DW built prob');
  if (MAKE_TASKS) Export.image.toDrive({image: pred, description: 'M3_' + c + '_predictors_2025', fileNamePrefix: 'M3_' + c + '_predictors_2025',
    crs: crs, scale: 30, region: region, folder: FOLDER, maxPixels: 1e13, formatOptions: {noData: -9999}});
  return ee.FeatureCollection([ee.Feature(null, stats(pred, aoi)).set({step: 3, city: c, product: 'predictors_2025',
    file: 'M3_' + c + '_predictors_2025.tif', crs: crs, n_bands: 24, s2_scenes: s2.size(), dw_images: dw.size()})]);
}

// ---------- [1] PREVIOUS STEP CHECK (reads your GEE task list) ----------
var NEED = {2: ['_LST_series'].concat(WITH_L8ONLY ? ['_LST_series_L8only'] : []),
            3: ['_NDVI_series'], 4: ['_predictors_2025']};
function previousStepOK(step) {
  if (!NEED[step]) { print('[1] PREVIOUS STEP: none (this is STEP 1)'); return true; }
  var ops = [];
  try { ops = ee.data.listOperations(500) || []; }
  catch (e) { print('[1] Could not read the task list (' + e + '). Check the Tasks tab yourself.'); return true; }
  var ok = true, lines = [];
  CITIES.forEach(function (c) {
    NEED[step].forEach(function (sfx) {
      var desc = 'M3_' + c + sfx, st = 'NOT STARTED';
      ops.forEach(function (o) {
        var m = o.metadata || {};
        if (m.description === desc && st !== 'SUCCEEDED') st = m.state;
      });
      lines.push((st === 'SUCCEEDED' ? 'OK   ' : 'WAIT ') + desc + ' : ' + st);
      if (st !== 'SUCCEEDED') ok = false;
    });
  });
  print('[1] PREVIOUS STEP ' + (step - 1) + ' exports:\n' + lines.join('\n'));
  print(ok ? '[1] -> previous step complete. Continuing.'
           : '[1] -> STOP: previous step not finished. No tasks created. Finish + verify STEP ' + (step - 1) + ' first (or set FORCE = true).');
  return ok;
}
var MAKE_TASKS = previousStepOK(STEP) || FORCE;

// ---------- [2] PER-CITY CHECKS + EXPORTS ----------
var manifest = ee.FeatureCollection([]);
CITIES.forEach(function (c) {
  Map.addLayer(ee.Image().paint(ee.FeatureCollection([ee.Feature(aoiOf(c))]), 0, 2), {palette: ['ffffff']}, c + ' boundary');
  if (STEP === 1) {
    manifest = manifest.merge(lstSeries(c, L89, ''));
    if (WITH_L8ONLY) manifest = manifest.merge(lstSeries(c, L8, '_L8only'));
  }
  if (STEP === 2) manifest = manifest.merge(ndviSeries(c));
  if (STEP === 3) manifest = manifest.merge(predictors(c));
});
if (STEP === 4) {
  var ERA5 = ee.ImageCollection('ECMWF/ERA5_LAND/MONTHLY_AGGR').select('temperature_2m');
  var feats = [];
  CITIES.forEach(function (c) {
    var reg = aoiOf(c).buffer(BUFFER_M).bounds();
    for (var y = Y0; y <= Y1; y++) {
      var d = season(y), s0 = L89.filterBounds(reg).filterDate(d[0], d[1]);
      feats.push(ee.Feature(null, {step: 4, city: c, season: y, n_scenes: s0.size(),
        mean_cloud_cover: s0.aggregate_mean('CLOUD_COVER'),
        era5_t2m_C: ERA5.filterDate(d[0], d[1]).mean().subtract(273.15)
          .reduceRegion({reducer: ee.Reducer.mean(), geometry: reg, scale: 11132}).get('temperature_2m')}));
    }
  });
  manifest = ee.FeatureCollection(feats);
  print('[2] CHECK: 48 rows; n_scenes > 0; era5_t2m_C ~18-28 C', manifest);
}

// ---------- [3] HANDOFF: what the next step uses ----------
var FILES = {1: CITIES.map(function (c) { return 'M3_' + c + '_LST_series.tif' + (WITH_L8ONLY ? ' + M3_' + c + '_LST_series_L8only.tif' : ''); }),
             2: CITIES.map(function (c) { return 'M3_' + c + '_NDVI_series.tif'; }),
             3: CITIES.map(function (c) { return 'M3_' + c + '_predictors_2025.tif'; }),
             4: ['M3_scene_counts_era5.csv']};
var NEXT = {1: 'Jupyter: run M3_verify_step.py with STEP = 1 -> then GEE: set STEP = 2',
            2: 'Jupyter: run M3_verify_step.py with STEP = 2 -> then GEE: set STEP = 3',
            3: 'Jupyter: run M3_verify_step.py with STEP = 3 -> then GEE: set STEP = 4',
            4: 'Jupyter: run M3_verify_step.py with STEP = 4 -> data package complete -> analysis notebook'};
if (MAKE_TASKS) {
  Export.table.toDrive({collection: manifest, description: 'M3_manifest_STEP' + STEP, folder: FOLDER,
    fileNamePrefix: 'M3_manifest_STEP' + STEP, fileFormat: 'CSV'});
  if (STEP === 4) Export.table.toDrive({collection: manifest, description: 'M3_scene_counts_era5', folder: FOLDER,
    fileNamePrefix: 'M3_scene_counts_era5', fileFormat: 'CSV'});
}
print('[3] HANDOFF STEP ' + STEP + (MAKE_TASKS ? '' : ' (NO TASKS CREATED)') + '\n' +
      '1) Tasks tab: click RUN on every task (images + M3_manifest_STEP' + STEP + ')\n' +
      '2) Download from Drive/M3_GEE to Desktop/M3_GEE/exports:\n   - ' + FILES[STEP].join('\n   - ') +
      '\n   - M3_manifest_STEP' + STEP + '.csv   <- used by the Jupyter check\n' +
      '3) NEXT: ' + NEXT[STEP]);
Map.centerObject(aoiOf('WDH'), 10);
