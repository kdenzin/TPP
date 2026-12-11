# imports
import pandas as pd
import numpy as np
import streamlit as st
import altair as alt
from altair.datasets import data
import matplotlib.pyplot as plt
from geopy.distance import geodesic
from sklearn.linear_model import LinearRegression
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error


# set title
st.set_page_config(page_title="MSU TPP Placements", layout="wide")
st.title("2025-2026 Teacher Preparation Program Placements")

# read in files
by_building = pd.read_csv("buildings.csv")
demographics = pd.read_csv("demographics_cleaned.csv")
placements = pd.read_csv("placements.csv")

# clean up demographics data set first
demo = demographics[demographics["BuildingName"] != "All Buildings"] # filter out district level data

# change column names so it is prettier on the legend
demo.rename(columns={'AMERICAN_INDIAN_ENROLLMENT':'American Indian',
                    'AFRICAN_AMERICAN_ENROLLMENT':'African American',
                    'HISPANIC_ENROLLMENT':'Hispanic',
                    'WHITE_ENROLLMENT':'White',
                    'HAWAIIAN_ENROLLMENT':'Hawaiian',
                    'ASIAN_ENROLLMENT':'Asian',
                    'TWO_OR_MORE_RACES_ENROLLMENT':'Two or More Races',
                    'ECONOMIC_DISADVANTAGED_ENROLLMENT':'Economically Disadvantaged',
                    'SPECIAL_EDUCATION_ENROLLMENT':'Special Education',
                    'ENGLISH_LANGUAGE_LEARNERS_ENROLLMENT':'English Language Learners'}, inplace=True)


# change column names so it is prettier on the legend
by_building.rename(columns={'AMERICAN_INDIAN_ENROLLMENT':'American Indian',
                    'AFRICAN_AMERICAN_ENROLLMENT':'African American',
                    'HISPANIC_ENROLLMENT':'Hispanic',
                    'WHITE_ENROLLMENT':'White',
                    'HAWAIIAN_ENROLLMENT':'Hawaiian',
                    'ASIAN_ENROLLMENT':'Asian',
                    'TWO_OR_MORE_RACES_ENROLLMENT':'Two or More Races',
                    'ECONOMIC_DISADVANTAGED_ENROLLMENT':'Economically Disadvantaged',
                    'SPECIAL_EDUCATION_ENROLLMENT':'Special Education',
                    'ENGLISH_LANGUAGE_LEARNERS_ENROLLMENT':'English Language Learners'
                    }, inplace=True)

by_building.replace(["Intern, Pre-Intern", "Pre-Intern, Intern"], value="Both", inplace=True) # only three colors for each status


# prompt and set up filters
st.sidebar.header("Filters")
st.sidebar.write("Filter the graphs by the below options.")

# filter results based on choices
teams = ['ELEM', 'ESL', 'SEC', 'SPED']
team_filter1 = st.sidebar.multiselect("Team", teams, default = teams)
st.sidebar.write("Note:")
st.sidebar.write("ELEM = Elementary")
st.sidebar.write("ESL = English as a Second Language")
st.sidebar.write("SEC = Secondary")
st.sidebar.write("SPED = Special Education")
filtered = by_building[np.where(by_building.TeamStr.str.contains('|'.join(team_filter1)),True,False)]


levels = ['Pre-Intern', 'Intern', 'Both']
team_filter2 = st.sidebar.multiselect("Level", levels, default = levels)
filtered = filtered[np.where(filtered.StatusStr.str.contains('|'.join(team_filter2)),True,False)]


# intro
st.subheader("Introduction")

intro1 = "Each year, the Michigan State University Teacher Preparation Program (TPP) places nearly one thousand students in clinical placements to prepare them to be teachers of records. The number of placements and the range of experiences that students encounter in these school buildings lead to significant amounts of data. These data are primarily of interest to the faculty and staff of the MSU TPP, most notably the Placement Coordinators who find and coordinate the mentor teachers and school buildings that students are placed in. It is also of interest to applicable external parties such as the TPP’s district partners, accreditor, the Michigan Department of Education (MDE), and other groups such as the Michigan Educator Workforce Initiative (MEWI)."
intro2 = "This project asks the following series of questions regarding the TPP Placements data:" 
intro3 = "  1) What type of schools and students are teacher candidates (MSU students who are placed in these clinical placements) gaining experience in before becoming the teacher of record? Does this reflect broader trends in the state of Michigan? "
intro4 = "  2) Where are teacher candidates placed across Michigan?"
intro5 = "  3) What factors influence the number of placements at partner school buildings?"


st.write(intro1)
st.write(intro2)
st.write(intro3)
st.write(intro4)
st.write(intro5)
st.write(" \n")

# intro table
st.subheader("Numbers at a Glance")
placement_counts = pd.DataFrame({"Measure": ["TPP Students (in placements)", "BK-12 School Buildings", 
                                             "Districts", "Average Distance from MSU (miles)"],
                                 "Counts":[len(placements["Identifier"].unique()), 
                                           len(by_building["BuildingName"].unique()), 
                                           len(by_building["DistrictName"].unique()),
                                           round(np.mean(by_building["Distance"]), 2)]})
st.dataframe(placement_counts)

# tabs
st.subheader("Explore the Data")
data, enrollment, cluster, Map = st.tabs(["About the data", "Partner vs All Michigan Schools", "School Clusters", "Map of Placements"])

# data

data.write("The following project combines three data sources:")
data.write("- student placement information compiled from MSU TPP internal documents. You can find more information at https://education.msu.edu/teacher-preparation")
data.write("- student enrollment counts from https://www.mischooldata.org/, the State of Michigan's official source for education data.")
data.write("- school building addresses from NCES. Find more information about NCES at https://nces.ed.gov/")
data.write("Note: A random identifier was used for each student to protect their information.")
data.write("\n")
data.write("\n")
data.write("Special thanks to Andrea, Ciera, Chris, Effat, Gail, Greg, Kyle, Nancy, Tonya and the rest of the TPP faculty and staff. This data wouldn't exist without their hard work!")

# add summary data

### visual number one ######################################################################################################################



enrollment.write("_School Demographics_")
enrollment.write("The following visualizations answers the following questions: What are the demographics and enrollments of the schools that TPP teacher candidates are placed at? How to TPP school partners compare to overall Michigan distributions?\n\n")


#list of columns to pull
race = ['American Indian', 'African American', 'Asian', 'Hawaiian', 'Hispanic', 'Two or More Races', 'White'] # ordered alphabetically

race_avg = {"Enrollment":race,
              "TPP Average":[],
              "MI Average":[]}


for c in race:
    race_avg["TPP Average"].append(np.mean(by_building[c]))
    race_avg["MI Average"].append(np.mean(demo[c]))

race_enrollments = pd.DataFrame(race_avg).sort_values(by=["TPP Average"], ascending=False)
enrollment.dataframe(race_enrollments)

# create the histograms
# should I have looped this? probably. please forgive me

# do this for each demographic available, stack in a 7 x 2 image

# custom colors
colors = ["#008208", "#7BBD00", "#49CFA5", "#CCFA7D", "#578800", "#42FF4F", "#0B9A6D"]

white_mi = alt.Chart(demo,title=alt.Title("All Michigan Building Demographics", subtitle="White Enrollment")).mark_bar(color= colors[0]
).encode(
    alt.X('White:Q', title="Percentage Enrollment").bin(maxbins=20).axis(format='%'),
    alt.Y('count()', title=None)
).properties(
    width=400,
    height=150
)

white_tpp = alt.Chart(filtered, title=alt.Title("MSU TPP Building Demographics", subtitle="White Enrollment")).mark_bar(color= colors[0]
).encode(
    alt.X('White:Q', title="Percentage Enrollment").bin(maxbins=20).axis(format='%'),
    alt.Y('count()', title="Count")
).properties(
    width=400,
    height=150
)

white = white_tpp | white_mi

black_mi = alt.Chart(demo, title=alt.Title(" ", subtitle="African American Enrollment")).mark_bar(color=colors[1]
).encode(
    alt.X('African American:Q', title="Percentage Enrollment").bin(maxbins=20).axis(format='%'),
    alt.Y('count()', title=None)
).properties(
    width=400,
    height=150
)

black_tpp = alt.Chart(filtered, title=alt.Title(" ", subtitle="African American Enrollment")).mark_bar(color=colors[1]
).encode(
    alt.X('African American:Q', title="Percentage Enrollment").bin(maxbins=20).axis(format='%'),
    alt.Y('count()', title="Count")
).properties(
    width=400,
    height=150
)

black = black_tpp | black_mi

hisp_mi = alt.Chart(demo, title=alt.Title(" ", subtitle="Hispanic Enrollment")).mark_bar(color=colors[3]
).encode(
    alt.X('Hispanic:Q', title="Percentage Enrollment").bin(maxbins=20).axis(format='%'),
    alt.Y('count()', title=None)
).properties(
    width=400,
    height=150
)

hisp_tpp = alt.Chart(filtered, title=alt.Title(" ", subtitle="Hispanic Enrollment")).mark_bar(color=colors[3]
).encode(
    alt.X('Hispanic:Q', title="Percentage Enrollment").bin(maxbins=20).axis(format='%'),
    alt.Y('count()', title="Count")
).properties(
    width=400,
    height=150
)

hisp = hisp_tpp | hisp_mi

asian_mi = alt.Chart(demo, title=alt.Title(" ", subtitle="Asian Enrollment")).mark_bar(color=colors[4]
).encode(
    alt.X('Asian:Q', title="Percentage Enrollment").bin(maxbins=20).axis(format='%'),
    alt.Y('count()', title=None)
).properties(
    width=400,
    height=150
)

asian_tpp = alt.Chart(filtered, title=alt.Title(" ", subtitle="Asian Enrollment")).mark_bar(color=colors[4]
).encode(
    alt.X('Asian:Q', title="Percentage Enrollment").bin(maxbins=20).axis(format='%'),
    alt.Y('count()', title="Count")
).properties(
    width=400,
    height=150
)

asian = asian_tpp | asian_mi

native_mi = alt.Chart(demo, title=alt.Title(" ", subtitle="American Indian Enrollment")).mark_bar(color=colors[5]
).encode(
    alt.X('American Indian:Q', title="Percentage Enrollment").bin(maxbins=20).axis(format='%'),
    alt.Y('count()', title=None)
).properties(
    width=400,
    height=150
)

native_tpp = alt.Chart(filtered, title=alt.Title(" ", subtitle="American Indian Enrollment")).mark_bar(color=colors[5]
).encode(
    alt.X('American Indian:Q', title="Percentage Enrollment").bin(maxbins=20).axis(format='%'),
    alt.Y('count()', title="Count")
).properties(
    width=400,
    height=150
)

native = native_tpp | native_mi

haw_mi = alt.Chart(demo, title=alt.Title(" ", subtitle="Hawaiian Enrollment")).mark_bar(color=colors[6]
).encode(
    alt.X('Hawaiian:Q', title="Percentage Enrollment").bin(maxbins=20).axis(format='%'),
    alt.Y('count()', title=None)
).properties(
    width=400,
    height=150
)

haw_tpp = alt.Chart(filtered, title=alt.Title(" ", subtitle="Hawaiian Enrollment")).mark_bar(color=colors[6]
).encode(
    alt.X('Hawaiian:Q', title="Percentage Enrollment").bin(maxbins=20).axis(format='%'),
    alt.Y('count()', title="Count")
).properties(
    width=400,
    height=150
)

hawaii = haw_tpp | haw_mi

two_mi = alt.Chart(demo, title=alt.Title(" ", subtitle="Two or more races Enrollment")).mark_bar(color=colors[2]
).encode(
    alt.X('Two or More Races:Q', title="Percentage Enrollment").bin(maxbins=20).axis(format='%'),
    alt.Y('count()', title=None)
).properties(
    width=400,
    height=150
)

two_tpp = alt.Chart(filtered, title=alt.Title(" ", subtitle="Two or more races Enrollment")).mark_bar(color=colors[2]
).encode(
    alt.X('Two or More Races:Q', title="Percentage Enrollment").bin(maxbins=20).axis(format='%'),
    alt.Y('count()', title="Count")
).properties(
    width=400,
    height=150
)

two = two_tpp | two_mi

visual1 = white & black & hisp & asian & native & hawaii & two

enrollment.altair_chart(visual1, use_container_width=False)

# analysis/comments



### visual number two ######################################################################################################################

enrollment.write("\n")
enrollment.write("_School Enrollments_")

# results filtered above

# custom colors
colors = ["#008208", "#7BBD00", "#0B9A6D"]

#list of columns to pull
cols_boxplot = ['Economically Disadvantaged', 'Special Education', 'English Language Learners']

tpp_box = alt.Chart(filtered, title=alt.Title("TPP School Building Enrollments", subtitle="2025-2026 Academic Year")).transform_fold(cols_boxplot, as_=["Measurement", "Percentage"]).mark_boxplot(size=50).encode(
    alt.X("Measurement:N", axis=alt.Axis(labels=False)),
    alt.Y("Percentage:Q", title="Percentage Enrollment"),
    color=alt.Color("Measurement:N").scale(domain=cols_boxplot, range=colors)
).properties(width=300)


demo = demo[demo["Economically Disadvantaged"]<1]

#list of columns to pull
cols_mi = ['Economically Disadvantaged', 'Special Education', 'English Language Learners']

mi_box = alt.Chart(demo, title=alt.Title("Michigan School Building Enrollments", subtitle="2025-2026 Academic Year")).transform_fold(cols_mi, as_=["Measurement", "Percentage"]).mark_boxplot(size=50).encode(
    alt.X("Measurement:N", axis=alt.Axis(labels=False)),
    alt.Y("Percentage:Q", title="Percentage Enrollment"),
    color=alt.Color("Measurement:N")
).properties(width=300)

# final visual 
visual2 = tpp_box | mi_box

enrollment.altair_chart(visual2, use_container_width=True)


# compare locale codes (ex rural, suburban, urban)
# reference: https://nces.ed.gov/programs/edge/Geographic/LocaleBoundaries

enrollment.write("_School Locales_")

mi_locales = demo["LOCALE_NAME"].value_counts()
mi_locales = mi_locales.rename_axis('Locale Code').reset_index(name='counts')
mi_locales["perct"] = mi_locales["counts"]/sum(mi_locales["counts"])

tpp_locales = filtered["LOCALE_NAME"].value_counts()
tpp_locales = tpp_locales.rename_axis('Locale Code').reset_index(name='counts')
tpp_locales["perct"] = tpp_locales["counts"]/sum(tpp_locales["counts"])

order = [ 'Not Specified', 'Rural: Remote', 'Rural: Distant', 'Rural: Fringe', 
         'Town: Remote','Town: Distant','Town: Fringe',
         'Suburb: Small','Suburb: Midsize','Suburb: Large', 
         'City: Small', 'City: Midsize','City: Large']

locale_tpp = alt.Chart(tpp_locales, title=alt.Title("MSU TPP School Locale Codes", subtitle="2025-2026 Academic Year")
).mark_bar(color="#0B9A6D").encode(
    alt.X("Locale Code:N").sort(order),
    alt.Y("perct:Q", title="Percentage of Schools"),
).properties(width=300)

locale_mi = alt.Chart(mi_locales, title=alt.Title("Michigan School Locale Codes", subtitle="2025-2026 Academic Year")
).mark_bar(color="#0B9A6D").encode(
    alt.X("Locale Code:N").sort(order),
    alt.Y("perct:Q", title=None),
).properties(width=300)

locale = locale_tpp | locale_mi

enrollment.altair_chart(locale)

# analysis/comments


### visual number three ######################################################################################################################

cluster.write("The following analysis answers the question: What factors influence the number of placements at partner school buildings?")

# find PCA

# drop the only private school and keep only numeric columns
by_building_num = by_building.dropna().select_dtypes(include=np.number) 

# remove numeric columns that are actually categorical 
# and the grade level enrollments as it will only lead to grouping secondary vs elementary schools
by_building_num.drop(columns=["ISDCode", "DistrictCode",'BuildingCode', 'CountyCode',
       'MISTEM_CODE', 'ZIP', 'LAT', 'LON','EARLY_MIDDLE_COLLEGE_ENROLLMENT', 'UNGRADED_ENROLLMENT', 'MALE_ENROLLMENT',
       'FEMALE_ENROLLMENT', 'PREKINDERGARTEN_ENROLLMENT',
       'KINDERGARTEN_ENROLLMENT', 'GRADE_1_ENROLLMENT', 'GRADE_2_ENROLLMENT',
       'GRADE_3_ENROLLMENT', 'GRADE_4_ENROLLMENT', 'GRADE_5_ENROLLMENT',
       'GRADE_6_ENROLLMENT', 'GRADE_7_ENROLLMENT', 'GRADE_8_ENROLLMENT',
       'GRADE_9_ENROLLMENT', 'GRADE_10_ENROLLMENT', 'GRADE_11_ENROLLMENT',
       'GRADE_12_ENROLLMENT'], inplace=True)


X = by_building_num
        
# scale data to give each column a fighting chance
sc = StandardScaler()
X_scaled = sc.fit_transform(X)

pca = PCA(n_components = 2) # plan to use kmeans afterwards, so we want just the two to visualize
X_scaled = pca.fit_transform(X_scaled) 

components = pd.DataFrame({"PCA1": X_scaled[:,0], "PCA2": X_scaled[:,1]})
var_ratio = sum(pca.explained_variance_ratio_)

# knn

# kmeans find best k

inertia = []
for k in range(1,11):
    kmeans_test = KMeans(n_clusters=k, n_init=1, random_state=42)
    kmeans_test.fit(X_scaled)
    inertia.append(kmeans_test.inertia_)

sse = pd.DataFrame({"k": range(1,11), "inertia":inertia})
inertia_graph = alt.Chart(sse).mark_circle(size=60).encode(
    x='k',
    y='inertia'
)

# chose 5 k values

cluster_centers = [[-0.95448452, -0.77745236],
       [ 1.90603   , -1.24149089],
       [ 4.92879018,  3.3519299 ],
       [ 2.317281  ,  2.09440763],
       [-1.33552036,  1.07522885]]
kmeans = KMeans(n_clusters=5, init = cluster_centers, n_init=1, random_state=42)
kmeans_fitted = kmeans.fit(X_scaled)


# compile building info, pca, and kmean labels

by_building_cluster = by_building.dropna()
by_building_cluster["PCA #1"] = X_scaled[:,0]
by_building_cluster["PCA #2"] = X_scaled[:,1]
by_building_cluster["Cluster"] = kmeans.labels_

colors = ["#008208", "#7BBD00", "#49CFA5", "#CCFA7D", "#578800", "#42FF4F", "#0B9A6D"]
domain = ["5", "4", '3', '2', '1']

knn_graph = alt.Chart(by_building_cluster,
                    title=alt.Title("School Building Clusters", 
                                    subtitle="KNN of PCA components of 2025-2026 partner schools.")).mark_circle(size=60).encode(
    x='PCA #1',
    y='PCA #2',
    color = alt.Color('Cluster:N').scale(range=colors),
    tooltip = ["BuildingName", "Distance", "Placements"]
)

cluster.altair_chart(knn_graph)

# create summary chart for clusters
by_building_cluster = by_building_cluster.round(3)
agg_cluster = by_building_cluster.groupby(["Cluster"]).agg(
    cluster_count = ("BuildingName", 'count'),
    avg_placements = ('Placements', 'mean'),
    avg_distance = ('Distance', 'mean'),
    avg_total_enrollment = ('TOTAL_ENROLLMENT','mean'),
    avg_white_e = ("White", 'mean'),
    avg_black_e = ("African American", 'mean'),
    avg_hispanic_e = ("Hispanic", 'mean'),
    avg_econ_dis_e = ("Economically Disadvantaged", 'mean'),
    avg_sped_e = ('Special Education', 'mean'),
    avg_ell_e = ('English Language Learners', 'mean')
)

# rename columns to make it prettier and more understandable
agg_cluster = pd.DataFrame(agg_cluster)
agg_cluster.rename(columns = {"cluster_count":"Count",
                              "avg_placements":"Average Placemetns",
                              "avg_distance":"Average Distance",
                              "avg_total_enrollment":"Average Enrollment",
                              "avg_white_e":"Average White Enrollment",
                              "avg_black_e":"Average Black Enrollment",
                              "avg_hispanic_e":"Average Hispanic Enrollment",
                              "avg_econ_dis_e":"Average Enonomically Disadvantaged Enrollment",
                              "avg_sped_e":"Average Special Education Enrollment",
                              "avg_ell_e": "Average English Language Learner Enrollment"}, inplace=True)
cluster.dataframe(agg_cluster)

# model performance 

model_perf = pd.DataFrame({"Measure of Performance":["PCA Explained Variance","KNN Inertia"],
                           "Result":[var_ratio, sse['inertia'][4]]})

cluster.dataframe(model_perf)

inertia_graph = alt.Chart(sse).mark_circle(size=60).encode(
    x='k',
    y='inertia'
)

cluster.altair_chart(inertia_graph)

### visual number four ######################################################################################################################

Map.write("\n")
Map.write("The following visualization answers the following questions: Where are students placed across Michigan? And at what quantity?\n\n")


min_lat = min(by_building["LAT"])
min_lon = min(by_building["LON"])
max_lat = max(by_building["LAT"])
max_lon = max(by_building["LON"])

# custom colors
domain = ["Pre-Intern", "Intern", "Both"]
colors = ["#008208", "#7BBD00", "#0B9A6D"]

filtered.rename(columns={"TeamStr":"Team(s)",
                    "StatusStr":"Level(s)"}, inplace=True) # had to move it after filtered b/c of the parentheses

# round numeric columns to make it look a bit nicer on the tooltip
filtered = filtered.round(2)

chart = alt.Chart(filtered).mark_point().encode(
    x=alt.X('LON:Q', title='Longitude').scale(domain=[min_lon-0.2, max_lon+0.2]),
    y=alt.Y('LAT:Q', title='Latitude').scale(domain=[min_lat-0.2, max_lat+0.2]),
    size=alt.StrokeWidth('Placements:N', legend=None),
    color=alt.Color('Level(s):N').scale(domain=domain, range=colors),
    tooltip=["BuildingName:N", "STREET:N", "CITY:N", "Distance:N", "Placements:N", "Team(s):N", "Experience:N", "Level(s):N",
                 'American Indian:N', 'African American:N', 'Asian:N', 'Hawaiian:N', 'Hispanic:N', 'White:N', 'Two or More Races:N']
).properties(
    width=600, height=350,
    title='Map of Placements'
).interactive()

Map.altair_chart(chart, use_container_width=True)
