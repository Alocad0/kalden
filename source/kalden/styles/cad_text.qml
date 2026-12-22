<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis version="3.40.0-Bratislava" styleCategories="Symbology|Labeling" labelsEnabled="1" hasScaleBasedVisibilityFlag="0">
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
            <Option type="QString" name="color" value="0,0,0,0" />
            <Option type="QString" name="name" value="circle" />
            <Option type="QString" name="outline_color" value="0,0,0,0" />
            <Option type="QString" name="outline_style" value="no" />
            <Option type="QString" name="size" value="0" />
            <Option type="QString" name="size_unit" value="MM" />
          </Option>
          <data_defined_properties>
            <Option type="Map">
              <Option type="QString" name="name" value="" />
              <Option type="QString" name="properties" />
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
  <labeling type="simple">
    <settings>
      <text-style fieldName="text" isExpression="0" fontFamily="Sans Serif" namedStyle="Regular" fontSize="0.25" fontSizeUnit="MapUnit" fontSizeMapUnitScale="3x:0,0,0,0,0,0" textColor="0,0,0,255" textOpacity="1" fontWeight="50" fontItalic="0" fontUnderline="0" fontStrikeout="0" fontLetterSpacing="0" fontWordSpacing="0" multilineHeight="1" allowHtml="0" previewBkgrdColor="#ffffff" />
      <text-format wrapChar="" autoWrapLength="0" multilineAlign="0" formatNumbers="0" decimals="3" plussign="0" />
      <placement placement="1" dist="0" distUnits="MM" xOffset="0" yOffset="0" offsetUnits="MM" angleOffset="0" preserveRotation="1" />
      <rendering scaleVisibility="0" fontLimitPixelSize="0" displayAll="1" upsidedownLabels="2" obstacle="0" limitNumLabels="0" zIndex="0" />
      <dd_properties>
        <Option type="Map">
          <Option type="QString" name="name" value="" />
          <Option type="Map" name="properties">
            <Option type="Map" name="AlwaysShow">
              <Option type="bool" name="active" value="true" />
              <Option type="QString" name="expression" value="true" />
              <Option type="int" name="type" value="3" />
            </Option>
            <Option type="Map" name="Color">
              <Option type="bool" name="active" value="true" />
              <Option type="QString" name="expression" value="coalesce(&quot;color&quot;, '#000000')" />
              <Option type="int" name="type" value="3" />
            </Option>
            <Option type="Map" name="Family">
              <Option type="bool" name="active" value="true" />
              <Option type="QString" name="expression" value="nullif(trim(&quot;font_family&quot;), '')" />
              <Option type="int" name="type" value="3" />
            </Option>
            <Option type="Map" name="FontOpacity">
              <Option type="bool" name="active" value="true" />
              <Option type="QString" name="expression" value="100 * clamp(0, coalesce(&quot;opacity&quot;, 1), 1)" />
              <Option type="int" name="type" value="3" />
            </Option>
            <Option type="Map" name="FontStretchFactor">
              <Option type="bool" name="active" value="true" />
              <Option type="QString" name="expression" value="round(clamp(1, 100 * coalesce(&quot;text_width_factor&quot;, 1), 4000))" />
              <Option type="int" name="type" value="3" />
            </Option>
            <Option type="Map" name="FontStyle">
              <Option type="bool" name="active" value="true" />
              <Option type="QString" name="expression" value="nullif(trim(&quot;font_style&quot;), '')" />
              <Option type="int" name="type" value="3" />
            </Option>
            <Option type="Map" name="Hali">
              <Option type="bool" name="active" value="true" />
              <Option type="QString" name="expression" value="CASE WHEN &quot;entity_type&quot; = 'MTEXT' THEN CASE WHEN coalesce(&quot;text_attachment&quot;, 1) IN (2,5,8) THEN 'Center' WHEN coalesce(&quot;text_attachment&quot;, 1) IN (3,6,9) THEN 'Right' ELSE 'Left' END WHEN &quot;text_halign&quot; IN (1,4) THEN 'Center' WHEN &quot;text_halign&quot; = 2 THEN 'Right' ELSE 'Left' END" />
              <Option type="int" name="type" value="3" />
            </Option>
            <Option type="Map" name="LabelRotation">
              <Option type="bool" name="active" value="true" />
              <Option type="QString" name="expression" value="(360 - (coalesce(&quot;rotation&quot;, 0) % 360)) % 360" />
              <Option type="int" name="type" value="3" />
            </Option>
            <Option type="Map" name="MultiLineAlignment">
              <Option type="bool" name="active" value="true" />
              <Option type="QString" name="expression" value="CASE WHEN &quot;entity_type&quot; = 'MTEXT' THEN CASE WHEN coalesce(&quot;text_attachment&quot;, 1) IN (2,5,8) THEN 'Center' WHEN coalesce(&quot;text_attachment&quot;, 1) IN (3,6,9) THEN 'Right' ELSE 'Left' END WHEN &quot;text_halign&quot; IN (1,4) THEN 'Center' WHEN &quot;text_halign&quot; = 2 THEN 'Right' ELSE 'Left' END" />
              <Option type="int" name="type" value="3" />
            </Option>
            <Option type="Map" name="OverlapHandling">
              <Option type="bool" name="active" value="true" />
              <Option type="QString" name="expression" value="'AlwaysAllow'" />
              <Option type="int" name="type" value="3" />
            </Option>
            <Option type="Map" name="PositionX">
              <Option type="bool" name="active" value="true" />
              <Option type="QString" name="expression" value="x($geometry)" />
              <Option type="int" name="type" value="3" />
            </Option>
            <Option type="Map" name="PositionY">
              <Option type="bool" name="active" value="true" />
              <Option type="QString" name="expression" value="y($geometry)" />
              <Option type="int" name="type" value="3" />
            </Option>
            <Option type="Map" name="Show">
              <Option type="bool" name="active" value="true" />
              <Option type="QString" name="expression" value="coalesce(&quot;visible&quot;, true) AND coalesce(&quot;opacity&quot;, 1) &gt; 0" />
              <Option type="int" name="type" value="3" />
            </Option>
            <Option type="Map" name="Size">
              <Option type="bool" name="active" value="true" />
              <Option type="QString" name="expression" value="CASE WHEN &quot;height&quot; &gt; 0 THEN &quot;height&quot; ELSE 0.25 END" />
              <Option type="int" name="type" value="3" />
            </Option>
            <Option type="Map" name="Vali">
              <Option type="bool" name="active" value="true" />
              <Option type="QString" name="expression" value="CASE WHEN &quot;entity_type&quot; = 'MTEXT' THEN CASE WHEN coalesce(&quot;text_attachment&quot;, 1) IN (1,2,3) THEN 'Top' WHEN coalesce(&quot;text_attachment&quot;, 1) IN (4,5,6) THEN 'Half' ELSE 'Bottom' END WHEN &quot;text_valign&quot; = 3 THEN 'Top' WHEN &quot;text_valign&quot; = 2 OR &quot;text_halign&quot; = 4 THEN 'Half' WHEN &quot;text_valign&quot; = 1 THEN 'Bottom' ELSE 'Base' END" />
              <Option type="int" name="type" value="3" />
            </Option>
          </Option>
          <Option type="QString" name="type" value="collection" />
        </Option>
      </dd_properties>
    </settings>
  </labeling>
</qgis>
