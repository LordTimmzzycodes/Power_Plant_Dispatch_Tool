# demand.py - Step 1a: Add daily pattern

def get_daily_factor(hour_of_day):
    """
    hour_of_day is 0 to 23.
    Returns a factor: <1.0 = low demand, >1.0 = high demand
    """
    # Start with normal = 1.0
    factor = 1.0

    # NIGHT: 0am to 5am -> low
    if hour_of_day >= 0 and hour_of_day <= 5:
        factor = 0.65

    # MORNING PEAK: 7am to 9am -> a bit high
    elif hour_of_day >= 7 and hour_of_day <= 9:
        factor = 1.15

    # EVENING PEAK: 18pm to 20pm -> highest
    elif hour_of_day >= 18 and hour_of_day <= 20:
        factor = 1.25

    # All other hours: 6am, 10am-17pm, 21pm-23pm -> normal
    else:
        factor = 1.0

    return factor
    
def get_seasonal_factor(day_of_year):
    """
    day_of_year is 0 to 364.
    0 = 1st Jan, 364 = 31st Dec
    Returns a factor: <1.0 = summer low, >1.0 = winter high
    """
    # Start with normal = 1.0
    factor = 1.0

    # WINTER: Jan + Feb -> high
    if day_of_year >= 0 and day_of_year <= 59:
        factor = 1.15

    # SPRING: Mar + Apr + May -> normal
    elif day_of_year >= 60 and day_of_year <= 151:
        factor = 1.0

    # SUMMER: Jun + Jul + Aug -> low
    elif day_of_year >= 152 and day_of_year <= 243:
        factor = 0.85

    # AUTUMN: Sep + Oct + Nov -> normal
    elif day_of_year >= 244 and day_of_year <= 334:
        factor = 1.0

    # WINTER AGAIN: Dec -> high
    else:
        factor = 1.15

    return factor

def get_weekly_factor(day_of_year):
    """
    day_of_year is 0 to 364.
    We assume Day 0 = Monday.
    Returns a factor: weekday high, weekend low
    """
    # What weekday is it? 0=Mon, 1=Tue, ... 5=Sat, 6=Sun
    weekday = day_of_year % 7

    # WEEKDAY: Mon to Fri -> a bit high
    if weekday >= 0 and weekday <= 4:
        factor = 1.03

    # SATURDAY -> a bit low
    elif weekday == 5:
        factor = 0.95

    # SUNDAY -> lowest
    else:
        factor = 0.90

    return factor

def normalize_demand(demand_list):
    """
    Takes a list of 8760 demands.
    Returns a new list where the average is exactly 662 MW,
    so the total is exactly 5800 GWh.
    """
    # 1. What do we HAVE now?
    total_now = sum(demand_list)
    average_now = total_now / len(demand_list)
    print(f"Before normalization: average = {average_now:.1f} MW, total = {total_now/1000:.0f} GWh")

    # 2. What do we WANT?
    target_average = 662

    # 3. Correction = WANT / HAVE
    correction = target_average / average_now
    print(f"Correction factor: {correction:.4f}")

    # 4. Apply the SAME correction to every hour
    normalized_list = []
    for demand in demand_list:
        normalized_list.append(demand * correction)

    # 5. Check it worked
    total_after = sum(normalized_list)
    average_after = total_after / len(normalized_list)
    print(f"After normalization: average = {average_after:.1f} MW, total = {total_after/1000:.0f} GWh")

    return normalized_list


def build_demand_profile():
    demand_list = []

    for hour_number in range(8760):
        # What hour of the day is this? -> for daily factor
        hour_of_day = hour_number % 24

        # What day of the year is this? -> for seasonal factor
        # Example: hour_number = 200 -> 200 // 24 = 8 -> Day 8 = 9th Jan
        day_of_year = hour_number // 24

        # Get BOTH factors
        daily_factor = get_daily_factor(hour_of_day)
        seasonal_factor = get_seasonal_factor(day_of_year)

        weekly_factor = get_weekly_factor(day_of_year)

        # Average x daily x seasonal x weekly
        demand = 662 * daily_factor * seasonal_factor * weekly_factor

        demand_list.append(demand)
        # NEW: Fix the total to exactly 5800 GWh
    demand_list = normalize_demand(demand_list)

    return demand_list