# Line 3 Downtime Report, Q3 2026

Prepared by: Production Engineering, Northwind Precision Plastics (sample data)
Period: 1 July to 30 September 2026. Line 3 runs two 350-tonne injection moulding machines
making automotive clips and connector housings, 3 shifts, 5 days a week.

## OEE summary

Line 3 OEE fell from 71.4% in Q2 to 62.8% in Q3, the lowest of our five lines (plant average
68.9%). Availability dropped from 84% to 76%, performance stayed at 91%, and quality fell
slightly from 93.4% to 90.8%. The availability loss is the main driver of the OEE drop.

## Top downtime causes (Q3, planned production time 1,560 hours)

1. Mould changeovers: 142 hours (38% of all downtime). Q3 had 61 changeovers, average 2 h 20 min
   each, because the number of small customer orders doubled. The best changeover recorded was
   55 minutes.
2. Mould temperature controller faults: 71 hours (19%). Mostly on machine M3-B; the controller is
   9 years old and spare parts take 3 weeks to arrive.
3. Waiting for material: 58 hours (16%). Resin and inserts arrived late at the line, mainly
   caused by picking errors and wrong stock levels in the warehouse (see the WMS cycle counting
   SOP and its known issues).
4. Unplanned maintenance (hydraulics, ejector pins): 49 hours (13%).
5. Other (quality holds, missing operators): 52 hours (14%).

## Scrap and quality

Scrap rose to 9.2% in Q3. Most scrap happens in the first 20 to 30 shots after a changeover
while the process stabilises, so changeovers also explain part of the quality loss.

## Actions proposed by the team

- Run a SMED workshop on Line 3 changeovers, target under 60 minutes per changeover by Q1 2027.
- Replace the M3-B temperature controller (quote requested, about USD 6,500).
- Fix the warehouse inventory accuracy problem with the warehouse team.
- Capture downtime reasons automatically instead of on paper (see MES rollout notes).
