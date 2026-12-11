
import xml.etree.ElementTree as ET

# 1. Read XML file
tree = ET.parse(r"F:\New folder\aaart\New folder\muni-fi-spr17_reduced.xml")

# 2. Get the root element
root = tree.getroot()


import pandas as pd

# Extract all classes
classes = root.findall("./courses/course/config/subpart/class")

# Store class information
classes_data = []

for class_item in classes:
    classes_data.append({
        "Class_ID": class_item.get("id"),
        "Limit": int(class_item.get("limit"))
    })

# Convert data into DataFrame
classes_df = pd.DataFrame(classes_data)


# Extract available time options
times_data = []

for class_item in classes:
    for time_option in class_item.findall("time"):
        times_data.append({
            "Class_ID": class_item.get("id"),
            "Days": time_option.get("days"),
            "Start": int(time_option.get("start")),
            "Length": int(time_option.get("length")),
            "Weeks": time_option.get("weeks"),
            "Penalty": int(time_option.get("penalty"))
        })

# Convert time options into DataFrame
times_df = pd.DataFrame(times_data)   

rooms = root.findall("./rooms/room")
# Extract room information
rooms_data = [] 

for room in rooms:
    rooms_data.append({
        "Room_ID": room.get("id"),
        "Capacity": int(room.get("capacity"))
    })

# Convert room data into DataFrame
rooms_df = pd.DataFrame(rooms_data)


# Extract available room options for each class
class_rooms_data = []

for class_item in classes:
    for room_option in class_item.findall("room"):
        class_rooms_data.append({
            "Class_ID": class_item.get("id"),
            "Room_ID": room_option.get("id"),
            "Penalty": int(room_option.get("penalty"))
        })

# Convert into DataFrame
class_rooms_df = pd.DataFrame(class_rooms_data)


# Extract student course requests
student_courses_data = []

for student in root.findall("./students/student"):
    student_id = student.get("id")

    for course in student.findall("course"):
        student_courses_data.append({
            "Student_ID": student_id,
            "Course_ID": course.get("id")
        })

# Convert into DataFrame
student_courses_df = pd.DataFrame(student_courses_data)


# Extract the relationship between courses and classes
course_classes_data = []

for course in root.findall("./courses/course"):
    course_id = course.get("id")

    for config in course.findall("config"):
        config_id = config.get("id")

        for subpart in config.findall("subpart"):
            subpart_id = subpart.get("id")

            for class_item in subpart.findall("class"):
                course_classes_data.append({
                    "Course_ID": course_id,
                    "Config_ID": config_id,
                    "Subpart_ID": subpart_id,
                    "Class_ID": class_item.get("id")
                })

# Convert into DataFrame
course_classes_df = pd.DataFrame(course_classes_data)


# Count classes for each course
classes_per_course = (
    course_classes_df
    .groupby("Course_ID")["Class_ID"]
    .count()
)


# Find the course with the maximum number of classes
largest_course_id = classes_per_course.idxmax()

print("\nLargest Course ID:", largest_course_id)

# Find this course in XML
largest_course = root.find(
    f"./courses/course[@id='{largest_course_id}']"
)

# Inspect its configurations and subparts
for config in largest_course.findall("config"):
    print("\nConfig ID:", config.get("id"))

    for subpart in config.findall("subpart"):
        print("Subpart ID:", subpart.get("id"))

        for class_item in subpart.findall("class"):
            print("Class ID:", class_item.get("id"),
                  "| Limit:", class_item.get("limit"))


print("\n--- Classes Per Course ---")
print(classes_per_course.head(10))

print("\nCourses with multiple classes:",
      (classes_per_course > 1).sum())

print("Maximum classes in one course:",
      classes_per_course.max())


print("\n--- Course Classes DataFrame ---")
print(course_classes_df.head())

print("\nTotal Course-Class Relationships:",
      len(course_classes_df))


print("\n--- Student Courses DataFrame ---")
print(student_courses_df.head())

print("\nTotal Student Course Requests:", len(student_courses_df))


print("\n--- Class Rooms DataFrame ---")
print(class_rooms_df.head())

print("\nTotal Class Room Options:", len(class_rooms_df))


print("\n--- Rooms DataFrame ---")
print(rooms_df.head())

print("\nTotal Rooms:", len(rooms_df))


print("\n--- Time Options DataFrame ---")
print(times_df.head())

print("\nTotal Time Options:", len(times_df))


print("\n--- Classes DataFrame ---")
print(classes_df.head())

print("\nTotal Classes:", len(classes_df))


# 3. Display dataset information
print("Dataset Name:", root.get("name"))
print("Number of Days:", root.get("nrDays"))
print("Number of Weeks:", root.get("nrWeeks"))

# 4. Count dataset elements
rooms = root.findall("./rooms/room")
courses = root.findall("./courses/course")
students = root.findall("./students/student")
classes = root.findall("./courses/course/config/subpart/class")
distributions = root.findall("./distributions/distribution")

print("\n--- Dataset Statistics ---")
print("Rooms:", len(rooms))
print("Courses:", len(courses))
print("Students:", len(students))
print("Classes:", len(classes))
print("Distribution Constraints:", len(distributions))

# 5. Display the first class
first_class = classes[0]

print("\n--- First Class ---")
print("Class ID:", first_class.get("id"))
print("Student Limit:", first_class.get("limit"))

print("\nTime Options:")
for time in first_class.findall("time"):
    print(time.attrib)

print("\nRoom Options:")
for room in first_class.findall("room"):
    print(room.attrib)

# Inspect Distribution Constraints

distributions = root.findall("./distributions/distribution")

for distribution in distributions[:5]:

    print("\nConstraint Type:", distribution.get("type"))
    print("Required:", distribution.get("required"))

    for class_item in distribution.findall("class"):
        print("Class ID:", class_item.get("id"))

# Count Distribution Constraint Types

distribution_types = {}

for distribution in distributions:
    constraint_type = distribution.get("type")

    if constraint_type in distribution_types:
        distribution_types[constraint_type] += 1
    else:
        distribution_types[constraint_type] = 1

print("\n--- Distribution Constraint Types ---")

for constraint_type, count in sorted(distribution_types.items()):
    print(constraint_type, ":", count)

# Count Required and Non-required Constraints

required_count = 0
non_required_count = 0

for distribution in distributions:

    if distribution.get("required") == "true":
        required_count += 1
    else:
        non_required_count += 1

print("\n--- Constraint Requirements ---")
print("Required Constraints:", required_count)
print("Non-required Constraints:", non_required_count)
print("Total:", required_count + non_required_count)
# Count Required and Non-required by Type

constraint_summary = {}

for distribution in distributions:

    constraint_type = distribution.get("type")
    required = distribution.get("required") == "true"

    if constraint_type not in constraint_summary:
        constraint_summary[constraint_type] = {
            "Required": 0,
            "Non_required": 0
        }

    if required:
        constraint_summary[constraint_type]["Required"] += 1
    else:
        constraint_summary[constraint_type]["Non_required"] += 1

print("\n--- Constraint Summary ---")

for constraint_type, counts in sorted(constraint_summary.items()):
    print(
        constraint_type,
        "| Required:", counts["Required"],
        "| Non-required:", counts["Non_required"]
    )

# Inspect First Student XML Structure

first_student = root.find("./students/student")

print("\n--- First Student ---")
print("Student ID:", first_student.get("id"))

for child in first_student:
    print("\nTag:", child.tag)
    print("Attributes:", child.attrib)

# Inspect Courses Requested by First Student

first_student_courses = [
    course.get("id")
    for course in first_student.findall("course")
]

for course_id in first_student_courses:

    course_element = root.find(
        f"./courses/course[@id='{course_id}']"
    )

    print("\nCourse ID:", course_id)

    for config in course_element.findall("config"):

        print(" Config:", config.get("id"))

        for subpart in config.findall("subpart"):

            print("  Subpart:", subpart.get("id"))

            for class_item in subpart.findall("class"):

                print(
                    "   Class:", class_item.get("id"),
                    "| Limit:", class_item.get("limit")
                )

# Inspect Parent-Child Class Relationships

parent_classes = []

for class_item in classes:

    parent_id = class_item.get("parent")

    if parent_id is not None:

        parent_classes.append({
            "Class_ID": class_item.get("id"),
            "Parent_ID": parent_id
        })

parent_df = pd.DataFrame(parent_classes)

print("\n--- Parent-Child Relationships ---")
print(parent_df.head(10))

print("\nTotal Parent-Child Relationships:", len(parent_df))

# Analyze Parent-Child Relationships

print("\nTotal Classes with Parent:", len(parent_df))

print("\nUnique Parent Classes:",
      parent_df["Parent_ID"].nunique())

children_per_parent = (
    parent_df
    .groupby("Parent_ID")["Class_ID"]
    .count()
)

print("\nChildren per Parent:")
print(children_per_parent.head(10))

print("\nMaximum Children for One Parent:",
      children_per_parent.max())
# Inspect Parent with Maximum Children

largest_parent_id = children_per_parent.idxmax()

print("\nLargest Parent ID:", largest_parent_id)

print("\nChildren:")

children = parent_df[
    parent_df["Parent_ID"] == largest_parent_id
]

print(children)
# Inspect Largest Parent and Its Children

class_ids = ["462", "463", "464", "465", "466", "467", "468"]

for class_id in class_ids:

    class_element = root.find(
        f".//class[@id='{class_id}']"
    )

    print("\nClass ID:", class_id)
    print("Parent:", class_element.get("parent"))
    print("Limit:", class_element.get("limit"))

    for course in root.findall("./courses/course"):
        for config in course.findall("config"):
            for subpart in config.findall("subpart"):
                for item in subpart.findall("class"):
                    if item.get("id") == class_id:
                        print("Course:", course.get("id"))
                        print("Config:", config.get("id"))
                        print("Subpart:", subpart.get("id"))

# Check Parent and Children Capacities

for parent_id in parent_df["Parent_ID"].unique():

    parent_class = root.find(
        f".//class[@id='{parent_id}']"
    )

    parent_limit = int(parent_class.get("limit"))

    children = parent_df[
        parent_df["Parent_ID"] == parent_id
    ]

    children_limit = 0

    for child_id in children["Class_ID"]:

        child_class = root.find(
            f".//class[@id='{child_id}']"
        )

        children_limit += int(child_class.get("limit"))

    print(
        f"Parent: {parent_id}",
        f"| Parent Limit: {parent_limit}",
        f"| Children Total: {children_limit}",
        f"| Difference: {parent_limit - children_limit}"
    )

# Analyze Class Duration

print("\n--- Class Duration Analysis ---")

print("Minimum Duration:", times_df["Length"].min())
print("Maximum Duration:", times_df["Length"].max())
print("Average Duration:", times_df["Length"].mean())

print("\nDuration Frequency:")
print(times_df["Length"].value_counts().sort_index())
# Analyze Days and Weeks Patterns

print("\n--- Days Distribution ---")
print(times_df["Days"].value_counts().head(10))

print("\n--- Weeks Distribution ---")
print(times_df["Weeks"].value_counts().head(10))

print("\nUnique Days Patterns:",
      times_df["Days"].nunique())

print("\nUnique Weeks Patterns:",
      times_df["Weeks"].nunique())
# Count Time Options Per Day

day_names = [
    "Day 1", "Day 2", "Day 3",
    "Day 4", "Day 5", "Day 6", "Day 7"
]

day_counts = {day: 0 for day in day_names}

for pattern in times_df["Days"]:

    for i, value in enumerate(pattern):

        if value == "1":
            day_counts[day_names[i]] += 1

print("\n--- Time Options Per Day ---")

for day, count in day_counts.items():

    print(day, ":", count)
# Analyze Class Start Times

print("\n--- Start Time Analysis ---")

start_counts = times_df["Start"].value_counts().sort_index()

print("Earliest Start:", times_df["Start"].min())
print("Latest Start:", times_df["Start"].max())

print("\nMost Common Start Times:")
print(times_df["Start"].value_counts().head(10))
# Count Students Per Course

course_student_counts = (
    student_courses_df
    .groupby("Course_ID")["Student_ID"]
    .nunique()
    .reset_index(name="Student_Count")
)
# Top 10 Most Requested Courses

top_courses = course_student_counts.sort_values(
    by="Student_Count",
    ascending=False
)

print("\n--- Top 10 Most Requested Courses ---")
print(top_courses.head(10).to_string(index=False))


print("\n--- Students Per Course ---")
print(course_student_counts.head(10))

print("\nTotal Courses Requested:",
      len(course_student_counts))

print("\nAverage Students Per Course:",
      course_student_counts["Student_Count"].mean())

print("\nMaximum Students in a Course:",
      course_student_counts["Student_Count"].max())

# Combine Course Demand with Course Classes

course_demand_df = course_classes_df.merge(
    course_student_counts,
    on="Course_ID",
    how="left"
)

course_demand_df["Student_Count"] = (
    course_demand_df["Student_Count"].fillna(0).astype(int)
)

print("\n--- Course Demand and Classes ---")
print(course_demand_df.head(10).to_string(index=False))

print("\nTotal Class Records:", len(course_demand_df))

print("\nCourses Without Student Requests:",
      (course_demand_df["Student_Count"] == 0).sum())
# Course-Level Summary

course_summary = (
    course_demand_df
    .groupby("Course_ID")
    .agg(
        Student_Count=("Student_Count", "first"),
        Class_Count=("Class_ID", "nunique")
    )
    .reset_index()
)

print("\n--- Course Summary ---")
print(course_summary.head(10).to_string(index=False))

print("\nTotal Unique Courses:", len(course_summary))

print("\nCourses Without Student Requests:",
      (course_summary["Student_Count"] == 0).sum())
# Analyze Room Options Per Class

room_counts = (
    class_rooms_df
    .groupby("Class_ID")
    .size()
    .reset_index(name="Room_Options")
)

class_room_summary = classes_df.merge(
    room_counts,
    on="Class_ID",
    how="left"
)

class_room_summary["Room_Options"] = (
    class_room_summary["Room_Options"].fillna(0).astype(int)
)

print("\n--- Room Options Analysis ---")

print("Classes With Room Options:",
      (class_room_summary["Room_Options"] > 0).sum())

print("Classes Without Room Options:",
      (class_room_summary["Room_Options"] == 0).sum())

print("\nAverage Room Options Per Class:",
      class_room_summary["Room_Options"].mean())

print("\nMaximum Room Options:",
      class_room_summary["Room_Options"].max())
# Analyze Room Capacity Compatibility

room_capacity_check = class_rooms_df.merge(
    rooms_df,
    on="Room_ID",
    how="left"
)

class_capacity = classes_df[
    ["Class_ID", "Limit"]
]

room_capacity_check = room_capacity_check.merge(
    class_capacity,
    on="Class_ID",
    how="left"
)

room_capacity_check["Capacity_OK"] = (
    room_capacity_check["Capacity"]
    >= room_capacity_check["Limit"]
)

print("\n--- Room Capacity Analysis ---")

print("Total Class-Room Options:",
      len(room_capacity_check))

print("Compatible Options:",
      room_capacity_check["Capacity_OK"].sum())

print("Incompatible Options:",
      (~room_capacity_check["Capacity_OK"]).sum())

print("\nCompatibility Percentage:",
      round(room_capacity_check["Capacity_OK"].mean() * 100, 2), "%")

# Check Classes With Compatible Rooms

compatible_rooms = room_capacity_check[
    room_capacity_check["Capacity_OK"] == True
]

compatible_class_counts = (
    compatible_rooms.groupby("Class_ID")
    .size()
)

classes_with_compatible_rooms = compatible_class_counts.index

classes_without_compatible_rooms = classes_df[
    ~classes_df["Class_ID"].isin(classes_with_compatible_rooms)
]

print("\n--- Compatible Room Availability ---")

print("Classes With Compatible Rooms:",
      len(classes_with_compatible_rooms))

print("Classes Without Compatible Rooms:",
      len(classes_without_compatible_rooms))

print("\nClasses Without Compatible Rooms:")
print(classes_without_compatible_rooms.to_string(index=False))
# Investigate Classes Without Compatible Rooms

classes_to_check = class_rooms_df.merge(
    rooms_df,
    on="Room_ID",
    how="left"
)

classes_to_check = classes_to_check.merge(
    classes_df,
    on="Class_ID",
    how="left"
)

classes_to_check = classes_to_check[
    classes_to_check["Class_ID"].isin(
        classes_without_compatible_rooms["Class_ID"]
    )
]

classes_to_check = classes_to_check[
    classes_to_check["Capacity"] < classes_to_check["Limit"]
]

print("\n--- Classes With Insufficient Room Capacity ---")

print(
    classes_to_check[
        ["Class_ID", "Limit", "Room_ID", "Capacity"]
    ].to_string(index=False)
)
