<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis version="3.40.0-Bratislava" styleCategories="Symbology|Labeling" labelsEnabled="0" hasScaleBasedVisibilityFlag="0">
  <renderer-v2 type="singleSymbol" symbollevels="0" forceraster="0" enableorderby="0" referencescale="-1">
    <symbols>
      <symbol type="line" name="0" alpha="1" clip_to_extent="1" force_rhr="0">
        <data_defined_properties>
          <Option type="Map">
            <Option type="QString" name="name" value="" />
            <Option type="QString" name="properties" />
            <Option type="QString" name="type" value="collection" />
          </Option>
        </data_defined_properties>
        <layer class="SimpleLine" enabled="1" locked="0" pass="0">
          <Option type="Map">
            <Option type="QString" name="align_dash_pattern" value="0" />
            <Option type="QString" name="capstyle" value="round" />
            <Option type="QString" name="customdash" value="5;2" />
            <Option type="QString" name="customdash_map_unit_scale" value="3x:0,0,0,0,0,0" />
            <Option type="QString" name="customdash_unit" value="MapUnit" />
            <Option type="QString" name="joinstyle" value="round" />
            <Option type="QString" name="line_color" value="0,0,0,255" />
            <Option type="QString" name="line_style" value="solid" />
            <Option type="QString" name="line_width" value="0.50" />
            <Option type="QString" name="line_width_map_unit_scale" value="3x:0,0,0,0,0,0" />
            <Option type="QString" name="line_width_unit" value="MM" />
            <Option type="QString" name="offset" value="0" />
            <Option type="QString" name="offset_map_unit_scale" value="3x:0,0,0,0,0,0" />
            <Option type="QString" name="offset_unit" value="MM" />
            <Option type="QString" name="trim_distance_end" value="0" />
            <Option type="QString" name="trim_distance_start" value="0" />
            <Option type="QString" name="tweak_dash_pattern_on_corners" value="0" />
            <Option type="QString" name="use_custom_dash" value="0" />
          </Option>
          <data_defined_properties>
            <Option type="Map">
              <Option type="QString" name="name" value="" />
              <Option type="Map" name="properties">
                <Option type="Map" name="enabled">
                  <Option type="bool" name="active" value="true" />
                  <Option type="QString" name="expression" value="coalesce(&quot;visible&quot;, true) AND NOT (coalesce(&quot;polyline_width&quot;, 0) &gt; 0) AND NOT (trim(coalesce(&quot;dash_pattern&quot;, '')) &lt;&gt; '' AND array_length(string_to_array(trim(coalesce(&quot;dash_pattern&quot;, '')), ';')) % 2 = 0)" />
                  <Option type="int" name="type" value="3" />
                </Option>
                <Option type="Map" name="outlineColor">
                  <Option type="bool" name="active" value="true" />
                  <Option type="QString" name="expression" value="set_color_part(coalesce(&quot;color&quot;, '#000000'), 'alpha', round(255 * clamp(0, coalesce(&quot;opacity&quot;, 1), 1)))" />
                  <Option type="int" name="type" value="3" />
                </Option>
                <Option type="Map" name="outlineWidth">
                  <Option type="bool" name="active" value="true" />
                  <Option type="QString" name="expression" value="max(0.30, 2.0 * (CASE WHEN &quot;linewidth&quot; &gt;= 0 THEN &quot;linewidth&quot; ELSE 0.25 END))" />
                  <Option type="int" name="type" value="3" />
                </Option>
              </Option>
              <Option type="QString" name="type" value="collection" />
            </Option>
          </data_defined_properties>
        </layer>
        <layer class="SimpleLine" enabled="1" locked="0" pass="0">
          <Option type="Map">
            <Option type="QString" name="align_dash_pattern" value="0" />
            <Option type="QString" name="capstyle" value="round" />
            <Option type="QString" name="customdash" value="5;2" />
            <Option type="QString" name="customdash_map_unit_scale" value="3x:0,0,0,0,0,0" />
            <Option type="QString" name="customdash_unit" value="MapUnit" />
            <Option type="QString" name="joinstyle" value="round" />
            <Option type="QString" name="line_color" value="0,0,0,255" />
            <Option type="QString" name="line_style" value="solid" />
            <Option type="QString" name="line_width" value="0.50" />
            <Option type="QString" name="line_width_map_unit_scale" value="3x:0,0,0,0,0,0" />
            <Option type="QString" name="line_width_unit" value="MM" />
            <Option type="QString" name="offset" value="0" />
            <Option type="QString" name="offset_map_unit_scale" value="3x:0,0,0,0,0,0" />
            <Option type="QString" name="offset_unit" value="MM" />
            <Option type="QString" name="trim_distance_end" value="0" />
            <Option type="QString" name="trim_distance_start" value="0" />
            <Option type="QString" name="tweak_dash_pattern_on_corners" value="0" />
            <Option type="QString" name="use_custom_dash" value="0" />
          </Option>
          <data_defined_properties>
            <Option type="Map">
              <Option type="QString" name="name" value="" />
              <Option type="Map" name="properties">
                <Option type="Map" name="customDash">
                  <Option type="bool" name="active" value="true" />
                  <Option type="QString" name="expression" value="array_to_string(array_foreach(string_to_array(trim(coalesce(&quot;dash_pattern&quot;, '')), ';'), to_string(max(0.000001, abs(to_real(@element))))), ';')" />
                  <Option type="int" name="type" value="3" />
                </Option>
                <Option type="Map" name="enabled">
                  <Option type="bool" name="active" value="true" />
                  <Option type="QString" name="expression" value="coalesce(&quot;visible&quot;, true) AND NOT (coalesce(&quot;polyline_width&quot;, 0) &gt; 0) AND (trim(coalesce(&quot;dash_pattern&quot;, '')) &lt;&gt; '' AND array_length(string_to_array(trim(coalesce(&quot;dash_pattern&quot;, '')), ';')) % 2 = 0)" />
                  <Option type="int" name="type" value="3" />
                </Option>
                <Option type="Map" name="outlineColor">
                  <Option type="bool" name="active" value="true" />
                  <Option type="QString" name="expression" value="set_color_part(coalesce(&quot;color&quot;, '#000000'), 'alpha', round(255 * clamp(0, coalesce(&quot;opacity&quot;, 1), 1)))" />
                  <Option type="int" name="type" value="3" />
                </Option>
                <Option type="Map" name="outlineWidth">
                  <Option type="bool" name="active" value="true" />
                  <Option type="QString" name="expression" value="max(0.30, 2.0 * (CASE WHEN &quot;linewidth&quot; &gt;= 0 THEN &quot;linewidth&quot; ELSE 0.25 END))" />
                  <Option type="int" name="type" value="3" />
                </Option>
              </Option>
              <Option type="QString" name="type" value="collection" />
            </Option>
          </data_defined_properties>
        </layer>
        <layer class="SimpleLine" enabled="1" locked="0" pass="0">
          <Option type="Map">
            <Option type="QString" name="align_dash_pattern" value="0" />
            <Option type="QString" name="capstyle" value="round" />
            <Option type="QString" name="customdash" value="5;2" />
            <Option type="QString" name="customdash_map_unit_scale" value="3x:0,0,0,0,0,0" />
            <Option type="QString" name="customdash_unit" value="MapUnit" />
            <Option type="QString" name="joinstyle" value="round" />
            <Option type="QString" name="line_color" value="0,0,0,255" />
            <Option type="QString" name="line_style" value="solid" />
            <Option type="QString" name="line_width" value="0.25" />
            <Option type="QString" name="line_width_map_unit_scale" value="3x:0,0,1,0.30,0,0" />
            <Option type="QString" name="line_width_unit" value="MapUnit" />
            <Option type="QString" name="offset" value="0" />
            <Option type="QString" name="offset_map_unit_scale" value="3x:0,0,0,0,0,0" />
            <Option type="QString" name="offset_unit" value="MM" />
            <Option type="QString" name="trim_distance_end" value="0" />
            <Option type="QString" name="trim_distance_start" value="0" />
            <Option type="QString" name="tweak_dash_pattern_on_corners" value="0" />
            <Option type="QString" name="use_custom_dash" value="0" />
          </Option>
          <data_defined_properties>
            <Option type="Map">
              <Option type="QString" name="name" value="" />
              <Option type="Map" name="properties">
                <Option type="Map" name="enabled">
                  <Option type="bool" name="active" value="true" />
                  <Option type="QString" name="expression" value="coalesce(&quot;visible&quot;, true) AND coalesce(&quot;polyline_width&quot;, 0) &gt; 0 AND NOT (trim(coalesce(&quot;dash_pattern&quot;, '')) &lt;&gt; '' AND array_length(string_to_array(trim(coalesce(&quot;dash_pattern&quot;, '')), ';')) % 2 = 0)" />
                  <Option type="int" name="type" value="3" />
                </Option>
                <Option type="Map" name="outlineColor">
                  <Option type="bool" name="active" value="true" />
                  <Option type="QString" name="expression" value="set_color_part(coalesce(&quot;color&quot;, '#000000'), 'alpha', round(255 * clamp(0, coalesce(&quot;opacity&quot;, 1), 1)))" />
                  <Option type="int" name="type" value="3" />
                </Option>
                <Option type="Map" name="outlineWidth">
                  <Option type="bool" name="active" value="true" />
                  <Option type="QString" name="expression" value="&quot;polyline_width&quot;" />
                  <Option type="int" name="type" value="3" />
                </Option>
              </Option>
              <Option type="QString" name="type" value="collection" />
            </Option>
          </data_defined_properties>
        </layer>
        <layer class="SimpleLine" enabled="1" locked="0" pass="0">
          <Option type="Map">
            <Option type="QString" name="align_dash_pattern" value="0" />
            <Option type="QString" name="capstyle" value="round" />
            <Option type="QString" name="customdash" value="5;2" />
            <Option type="QString" name="customdash_map_unit_scale" value="3x:0,0,0,0,0,0" />
            <Option type="QString" name="customdash_unit" value="MapUnit" />
            <Option type="QString" name="joinstyle" value="round" />
            <Option type="QString" name="line_color" value="0,0,0,255" />
            <Option type="QString" name="line_style" value="solid" />
            <Option type="QString" name="line_width" value="0.25" />
            <Option type="QString" name="line_width_map_unit_scale" value="3x:0,0,1,0.30,0,0" />
            <Option type="QString" name="line_width_unit" value="MapUnit" />
            <Option type="QString" name="offset" value="0" />
            <Option type="QString" name="offset_map_unit_scale" value="3x:0,0,0,0,0,0" />
            <Option type="QString" name="offset_unit" value="MM" />
            <Option type="QString" name="trim_distance_end" value="0" />
            <Option type="QString" name="trim_distance_start" value="0" />
            <Option type="QString" name="tweak_dash_pattern_on_corners" value="0" />
            <Option type="QString" name="use_custom_dash" value="0" />
          </Option>
          <data_defined_properties>
            <Option type="Map">
              <Option type="QString" name="name" value="" />
              <Option type="Map" name="properties">
                <Option type="Map" name="customDash">
                  <Option type="bool" name="active" value="true" />
                  <Option type="QString" name="expression" value="array_to_string(array_foreach(string_to_array(trim(coalesce(&quot;dash_pattern&quot;, '')), ';'), to_string(max(0.000001, abs(to_real(@element))))), ';')" />
                  <Option type="int" name="type" value="3" />
                </Option>
                <Option type="Map" name="enabled">
                  <Option type="bool" name="active" value="true" />
                  <Option type="QString" name="expression" value="coalesce(&quot;visible&quot;, true) AND coalesce(&quot;polyline_width&quot;, 0) &gt; 0 AND (trim(coalesce(&quot;dash_pattern&quot;, '')) &lt;&gt; '' AND array_length(string_to_array(trim(coalesce(&quot;dash_pattern&quot;, '')), ';')) % 2 = 0)" />
                  <Option type="int" name="type" value="3" />
                </Option>
                <Option type="Map" name="outlineColor">
                  <Option type="bool" name="active" value="true" />
                  <Option type="QString" name="expression" value="set_color_part(coalesce(&quot;color&quot;, '#000000'), 'alpha', round(255 * clamp(0, coalesce(&quot;opacity&quot;, 1), 1)))" />
                  <Option type="int" name="type" value="3" />
                </Option>
                <Option type="Map" name="outlineWidth">
                  <Option type="bool" name="active" value="true" />
                  <Option type="QString" name="expression" value="&quot;polyline_width&quot;" />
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
  <layerGeometryType>1</layerGeometryType>
</qgis>
