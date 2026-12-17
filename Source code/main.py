from demand import build_demand_profile

my_list = build_demand_profile()

# Let's check 24 hours of ONE day - Day 1
# Hours 0-23 = first day
print("First day, hour by hour:")
for h in range(24):
    print(f"Hour {h:2} -> {my_list[h]:.0f} MW")

print("\nCheck:")
print(f"3am should be low: {my_list[3]:.0f} MW")
print(f"8am should be medium-high: {my_list[8]:.0f} MW")
print(f"19pm should be highest: {my_list[19]:.0f} MW")
print("Check Winter vs Summer, same hour 19pm:")
# Jan: Day 10, Hour 19 -> hour_number = 10*24 + 19 = 259
print(f"Winter 19pm (Jan): {my_list[259]:.0f} MW - should be highest")

# July: Day 180, Hour 19 -> hour_number = 180*24 + 19 = 4339
print(f"Summer 19pm (July): {my_list[4339]:.0f} MW - should be lower")

print("\nCheck Night:")
# Jan 3am: Day 10, Hour 3 -> 10*24 + 3 = 243
print(f"Winter 3am: {my_list[243]:.0f} MW")
# July 3am: Day 180, Hour 3 -> 180*24 + 3 = 4323
print(f"Summer 3am: {my_list[4323]:.0f} MW - should be lowest of all")

print("\nCheck Average still makes sense:")
print(f"Average of all 8760 hours: {sum(my_list)/len(my_list):.0f} MW - should be close to 662")

print("Same hour, same season, different weekday:")
print("Winter Monday 19pm vs Winter Sunday 19pm")
# Monday: Day 0, Hour 19 -> 0*24 + 19 = 19
print(f"Monday 19pm (Jan): {my_list[19]:.0f} MW")
# Sunday: Day 6, Hour 19 -> 6*24 + 19 = 163
print(f"Sunday 19pm (Jan): {my_list[163]:.0f} MW - should be lower")

print("\nCheck average:")
print(f"Average: {sum(my_list)/len(my_list):.0f} MW - should still be close to 662")

from demand import build_demand_profile

my_list = build_demand_profile()

print("\nFinal check:")
print(f"Number of hours: {len(my_list)} - should be 8760")
print(f"Total: {sum(my_list)/1000:.0f} GWh - should be exactly 5800 GWh")
print(f"Average: {sum(my_list)/len(my_list):.1f} MW - should be exactly 662.0 MW")
print(f"Highest hour: {max(my_list):.0f} MW - should be winter weekday evening")
print(f"Lowest hour: {min(my_list):.0f} MW - should be summer Sunday night")