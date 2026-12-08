# SOP WH-07: Cycle Counting in the Main Warehouse

Owner: Warehouse Manager, Northwind Precision Plastics (sample data). Version 3, March 2026.

## Purpose

Keep system stock (in the warehouse management system, WMS) equal to physical stock without
stopping the warehouse for a full annual inventory.

## ABC classes and count frequency

- A items (resins, metal inserts; 12% of SKUs, 74% of consumption value): counted every 2 weeks.
- B items (colourants, packaging; 23% of SKUs): counted monthly.
- C items (consumables; 65% of SKUs): counted quarterly.

## Procedure

1. The WMS generates the daily count list at 06:00.
2. Counters scan the bin barcode, count, and enter the quantity on the handheld. The system
   quantity is hidden from the counter (blind count).
3. Differences above 2% or USD 200 are recounted by a second person before adjustment.
4. Adjustments are approved by the warehouse supervisor and logged with a reason code.

## Inventory accuracy KPI

Target: 98.5% of counted locations correct. Actual Q3 2026: 94.1% (Q2: 97.2%).

## Known issues (Q3 2026)

- Two new temporary staff were not trained on blind counting; several counts copied the
  system quantity.
- Resin bags are often moved to overflow locations without a scan, so the WMS shows stock in
  the wrong bin and pickers send the wrong lot or report shortages.
- These errors caused late material deliveries to production lines, especially Line 3.
