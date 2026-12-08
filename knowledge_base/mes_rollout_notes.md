# MES Pilot: Project Notes

Northwind Precision Plastics (sample data). Status: planning, November 2026.

## Why

Today operators record downtime reasons, scrap counts and lot numbers on paper travellers that
are typed into Excel once a week. Data is late, incomplete (about 30% of downtime has no reason
code) and cannot be linked to ERP work orders.

## Scope of the pilot

- Line 3 first (lowest OEE), then all five lines.
- Automatic machine state capture (running / stopped / changeover) from the moulding machines'
  OPC UA interface.
- Operator tablet for downtime reason codes, scrap and first-article approval.
- Real-time OEE dashboard per line and shift.
- Integration: work orders downloaded from ERP; produced quantities and scrap sent back to ERP;
  material requests sent to the WMS so the warehouse sees line demand in real time.

## Success criteria

- 95% of downtime minutes with a reason code within 3 months.
- OEE visible per shift instead of per week.
- Material waiting time on Line 3 reduced by half.

## Open questions

- Buy a commercial MES or extend our ERP vendor's production module?
- Who owns the master data (reason codes, cycle times)?
