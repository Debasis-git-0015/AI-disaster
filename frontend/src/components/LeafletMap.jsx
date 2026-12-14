import React, { useEffect, useRef } from "react";
import L from "leaflet";

function tierColor(score) {
  if (score >= 75) return "#dc2626";
  if (score >= 50) return "#ea580c";
  if (score >= 25) return "#d97706";
  return "#0d9488";
}

export function LeafletExposureMap({
  locations,
  rankings,
  selectedLocationId,
  onSelectLocation,
}) {
  const mapDivRef = useRef(null);
  const mapInstanceRef = useRef(null);

  useEffect(() => {
    if (!mapDivRef.current) return;
    const items = rankings?.length ? rankings : locations || [];
    if (!items.length) return;

    if (mapInstanceRef.current) {
      mapInstanceRef.current.remove();
      mapInstanceRef.current = null;
    }

    const map = L.map(mapDivRef.current, {
      center: [21.0, 81.5],
      zoom: 5,
      scrollWheelZoom: true,
    });
    mapInstanceRef.current = map;

    L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
      attribution: "&copy; OpenStreetMap contributors",
      maxZoom: 18,
    }).addTo(map);

    const bounds = [];
    items.forEach((loc) => {
      const score = loc.peak_risk_score ?? 45;
      const color = tierColor(score);
      const isSelected = loc.location_id === selectedLocationId;
      const isPartial = loc.monitoring_status !== "full";
      const radius = (isSelected ? 12 : 9) + Math.min(8, (loc.historical_event_count || 0));

      const marker = L.circleMarker([loc.latitude, loc.longitude], {
        radius,
        color: isSelected ? "#0284c7" : "#0f172a",
        weight: isSelected ? 3.5 : isPartial ? 2 : 1.5,
        dashArray: isPartial && !isSelected ? "4 3" : null,
        fillColor: color,
        fillOpacity: isSelected ? 0.95 : 0.8,
      }).addTo(map);

      const domHazard = loc.dominant_hazard || "Flood";
      marker.bindTooltip(
        `${loc.location_name}${loc.peak_risk_score != null ? ` · Peak ${loc.peak_risk_score.toFixed(0)}` : ""} (${domHazard})`,
        { direction: "top" }
      );

      marker.on("click", () => {
        onSelectLocation(loc.location_id, domHazard);
      });

      bounds.push([loc.latitude, loc.longitude]);
    });

    if (bounds.length) {
      map.fitBounds(bounds, { padding: [26, 26] });
    }

    return () => {
      if (mapInstanceRef.current) {
        mapInstanceRef.current.remove();
        mapInstanceRef.current = null;
      }
    };
  }, [locations, rankings, selectedLocationId, onSelectLocation]);

  return (
    <div
      ref={mapDivRef}
      style={{
        height: 335,
        width: "100%",
        borderRadius: 10,
        border: "1px solid #e2e8f0",
        background: "#f1f5f9",
      }}
    />
  );
}
