<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis version="3.40.0-Bratislava" styleCategories="Symbology|Labeling" labelsEnabled="0" hasScaleBasedVisibilityFlag="0">
  <renderer-v2 type="singleSymbol" symbollevels="0" forceraster="0" enableorderby="0" referencescale="-1">
    <symbols>
      <symbol type="marker" name="0" alpha="1" clip_to_extent="1" force_rhr="0">
        <data_defined_properties>
          <Option type="Map">
            <Option type="QString" name="name" value="" />
            <Option type="QString" name="properties" />
            <Option type="QString" name="type" value="collection" />
          </Option>
        </data_defined_properties>
        <layer class="SimpleMarker" enabled="1" locked="0" pass="0">
          <Option type="Map">
            <Option type="QString" name="angle" value="0" />
            <Option type="QString" name="cap_style" value="round" />
            <Option type="QString" name="color" value="0,0,0,255" />
            <Option type="QString" name="horizontal_anchor_point" value="1" />
            <Option type="QString" name="joinstyle" value="round" />
            <Option type="QString" name="name" value="circle" />
            <Option type="QString" name="offset" value="0,0" />
            <Option type="QString" name="offset_map_unit_scale" value="3x:0,0,0,0,0,0" />
            <Option type="QString" name="offset_unit" value="MM" />
            <Option type="QString" name="outline_color" value="0,0,0,255" />
            <Option type="QString" name="outline_style" value="solid" />
            <Option type="QString" name="outline_width" value="0.18" />
            <Option type="QString" name="outline_width_map_unit_scale" value="3x:0,0,0,0,0,0" />
            <Option type="QString" name="outline_width_unit" value="MM" />
            <Option type="QString" name="scale_method" value="diameter" />
            <Option type="QString" name="size" value="1.5" />
            <Option type="QString" name="size_map_unit_scale" value="3x:0,0,0,0,0,0" />
            <Option type="QString" name="size_unit" value="MM" />
            <Option type="QString" name="vertical_anchor_point" value="1" />
          </Option>
          <data_defined_properties>
            <Option type="Map">
              <Option type="QString" name="name" value="" />
              <Option type="Map" name="properties">
                <Option type="Map" name="angle">
                  <Option type="bool" name="active" value="true" />
                  <Option type="QString" name="expression" value="-coalesce(attribute(@feature, 'rotation'), 0)" />
                  <Option type="int" name="type" value="3" />
                </Option>
                <Option type="Map" name="enabled">
                  <Option type="bool" name="active" value="true" />
                  <Option type="QString" name="expression" value="coalesce(&quot;visible&quot;, true) AND NOT (&quot;entity_type&quot; = 'POINT' AND coalesce(&quot;point_mode&quot;, 0) = 1) AND NOT (coalesce(attribute(@feature, 'radius'), 0) &gt; 0 OR (&quot;entity_type&quot; = 'POINT' AND coalesce(&quot;point_size&quot;, 0) &gt; 0))" />
                  <Option type="int" name="type" value="3" />
                </Option>
                <Option type="Map" name="fillColor">
                  <Option type="bool" name="active" value="true" />
                  <Option type="QString" name="expression" value="CASE WHEN coalesce(attribute(@feature, 'radius'), 0) &gt; 0 OR coalesce(&quot;point_mode&quot;, 0) &gt;= 32 THEN '0,0,0,0' ELSE set_color_part(coalesce(&quot;color&quot;, '#000000'), 'alpha', round(255 * clamp(0, coalesce(&quot;opacity&quot;, 1), 1))) END" />
                  <Option type="int" name="type" value="3" />
                </Option>
                <Option type="Map" name="name">
                  <Option type="bool" name="active" value="true" />
                  <Option type="QString" name="expression" value="CASE WHEN coalesce(attribute(@feature, 'radius'), 0) &gt; 0 THEN 'circle' WHEN coalesce(&quot;point_mode&quot;, 0) &gt;= 64 THEN 'square' WHEN coalesce(&quot;point_mode&quot;, 0) &gt;= 32 THEN 'circle' WHEN coalesce(&quot;point_mode&quot;, 0) % 32 = 2 THEN 'cross' WHEN coalesce(&quot;point_mode&quot;, 0) % 32 = 3 THEN 'cross2' WHEN coalesce(&quot;point_mode&quot;, 0) % 32 = 4 THEN 'line' ELSE 'circle' END" />
                  <Option type="int" name="type" value="3" />
                </Option>
                <Option type="Map" name="outlineColor">
                  <Option type="bool" name="active" value="true" />
                  <Option type="QString" name="expression" value="set_color_part(coalesce(&quot;color&quot;, '#000000'), 'alpha', round(255 * clamp(0, coalesce(&quot;opacity&quot;, 1), 1)))" />
                  <Option type="int" name="type" value="3" />
                </Option>
                <Option type="Map" name="outlineWidth">
                  <Option type="bool" name="active" value="true" />
                  <Option type="QString" name="expression" value="CASE WHEN &quot;linewidth&quot; &gt;= 0 THEN &quot;linewidth&quot; ELSE 0.25 END" />
                  <Option type="int" name="type" value="3" />
                </Option>
              </Option>
              <Option type="QString" name="type" value="collection" />
            </Option>
          </data_defined_properties>
        </layer>
        <layer class="SimpleMarker" enabled="1" locked="0" pass="0">
          <Option type="Map">
            <Option type="QString" name="angle" value="0" />
            <Option type="QString" name="cap_style" value="round" />
            <Option type="QString" name="color" value="0,0,0,255" />
            <Option type="QString" name="horizontal_anchor_point" value="1" />
            <Option type="QString" name="joinstyle" value="round" />
            <Option type="QString" name="name" value="circle" />
            <Option type="QString" name="offset" value="0,0" />
            <Option type="QString" name="offset_map_unit_scale" value="3x:0,0,0,0,0,0" />
            <Option type="QString" name="offset_unit" value="MM" />
            <Option type="QString" name="outline_color" value="0,0,0,255" />
            <Option type="QString" name="outline_style" value="solid" />
            <Option type="QString" name="outline_width" value="0.18" />
            <Option type="QString" name="outline_width_map_unit_scale" value="3x:0,0,0,0,0,0" />
            <Option type="QString" name="outline_width_unit" value="MM" />
            <Option type="QString" name="scale_method" value="diameter" />
            <Option type="QString" name="size" value="1.5" />
            <Option type="QString" name="size_map_unit_scale" value="3x:0,0,0,0,0,0" />
            <Option type="QString" name="size_unit" value="MapUnit" />
            <Option type="QString" name="vertical_anchor_point" value="1" />
          </Option>
          <data_defined_properties>
            <Option type="Map">
              <Option type="QString" name="name" value="" />
              <Option type="Map" name="properties">
                <Option type="Map" name="angle">
                  <Option type="bool" name="active" value="true" />
                  <Option type="QString" name="expression" value="-coalesce(attribute(@feature, 'rotation'), 0)" />
                  <Option type="int" name="type" value="3" />
                </Option>
                <Option type="Map" name="enabled">
                  <Option type="bool" name="active" value="true" />
                  <Option type="QString" name="expression" value="coalesce(&quot;visible&quot;, true) AND NOT (&quot;entity_type&quot; = 'POINT' AND coalesce(&quot;point_mode&quot;, 0) = 1) AND (coalesce(attribute(@feature, 'radius'), 0) &gt; 0 OR (&quot;entity_type&quot; = 'POINT' AND coalesce(&quot;point_size&quot;, 0) &gt; 0))" />
                  <Option type="int" name="type" value="3" />
                </Option>
                <Option type="Map" name="fillColor">
                  <Option type="bool" name="active" value="true" />
                  <Option type="QString" name="expression" value="CASE WHEN coalesce(attribute(@feature, 'radius'), 0) &gt; 0 OR coalesce(&quot;point_mode&quot;, 0) &gt;= 32 THEN '0,0,0,0' ELSE set_color_part(coalesce(&quot;color&quot;, '#000000'), 'alpha', round(255 * clamp(0, coalesce(&quot;opacity&quot;, 1), 1))) END" />
                  <Option type="int" name="type" value="3" />
                </Option>
                <Option type="Map" name="name">
                  <Option type="bool" name="active" value="true" />
                  <Option type="QString" name="expression" value="CASE WHEN coalesce(attribute(@feature, 'radius'), 0) &gt; 0 THEN 'circle' WHEN coalesce(&quot;point_mode&quot;, 0) &gt;= 64 THEN 'square' WHEN coalesce(&quot;point_mode&quot;, 0) &gt;= 32 THEN 'circle' WHEN coalesce(&quot;point_mode&quot;, 0) % 32 = 2 THEN 'cross' WHEN coalesce(&quot;point_mode&quot;, 0) % 32 = 3 THEN 'cross2' WHEN coalesce(&quot;point_mode&quot;, 0) % 32 = 4 THEN 'line' ELSE 'circle' END" />
                  <Option type="int" name="type" value="3" />
                </Option>
                <Option type="Map" name="outlineColor">
                  <Option type="bool" name="active" value="true" />
                  <Option type="QString" name="expression" value="set_color_part(coalesce(&quot;color&quot;, '#000000'), 'alpha', round(255 * clamp(0, coalesce(&quot;opacity&quot;, 1), 1)))" />
                  <Option type="int" name="type" value="3" />
                </Option>
                <Option type="Map" name="outlineWidth">
                  <Option type="bool" name="active" value="true" />
                  <Option type="QString" name="expression" value="CASE WHEN &quot;linewidth&quot; &gt;= 0 THEN &quot;linewidth&quot; ELSE 0.25 END" />
                  <Option type="int" name="type" value="3" />
                </Option>
                <Option type="Map" name="size">
                  <Option type="bool" name="active" value="true" />
                  <Option type="QString" name="expression" value="CASE WHEN coalesce(attribute(@feature, 'radius'), 0) &gt; 0 THEN 2 * coalesce(attribute(@feature, 'radius'), 0) ELSE &quot;point_size&quot; END" />
                  <Option type="int" name="type" value="3" />
                </Option>
              </Option>
              <Option type="QString" name="type" value="collection" />
            </Option>
          </data_defined_properties>
        </layer>
      </symbol>
    </symbols>
  </renderer-v2>
  <blendMode>0</blendMode>
  <featureBlendMode>0</featureBlendMode>
  <layerOpacity>1</layerOpacity>
  <layerGeometryType>0</layerGeometryType>
</qgis>
