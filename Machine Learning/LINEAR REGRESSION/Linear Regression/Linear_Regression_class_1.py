#!/usr/bin/env python
# coding: utf-8

# ## USED CAR RECOMMENDATION PROJECT
# - PRICE PREDICTION MODEL

# In[1]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set()

# TO AVOID ELLIPSES BETWEEN COLUMN NAMES
pd.options.display.max_columns = None
pd.options.display.max_rows = None


# In[2]:


cars = pd.read_csv("./Dataset/CarPrice.csv")


# In[3]:


cars.head(5)


# In[4]:


cars.info()


# In[5]:


cars["CarName"]


# In[6]:


#Here, split function makes a list from carnames, e.g[alfa-romero, Quadrifoglio],[audi, 100, ls]....

#then we did indexing to fetch name of brand from index [0] and saved that into 'company_name'

company_names = cars["CarName"].apply(lambda x: x.split(" ")[0])
company_names


# ### INSERT() method
# - The insert() method allows us to insert a new column to an existing DataFrame.
# - Syntax: `df.insert(location, name_for_column, value, allow_duplicates[True/False])`

# In[7]:


# to insert as a new column on specific position we use 'df.insert()'
cars.insert(3, "company_name", company_names)
cars


# In[8]:


cars.drop(["CarName"], axis=1, inplace=True)


# In[9]:


cars.company_name = cars.company_name.str.lower()
cars.head()


# In[10]:


cars.company_name.unique()


# - Multiple duplicate values of `company names` with wrong spelling.
# - Writing a function that will take two parameters `wrong name`,`correct name` 

# In[11]:


def replace_company_name(wrong_name, correct_name):
    cars.company_name.replace(wrong_name, correct_name, inplace=True)


# In[12]:


replace_company_name("alfa-romero'","alfa-romeo")


# In[13]:


replace_company_name("maxda","mazda")


# In[14]:


replace_company_name("porcshce","porsche")


# In[15]:


replace_company_name("toyouta","toyota")


# In[16]:


replace_company_name("vokswagen","volkswagen")


# In[17]:


replace_company_name("vw","volkswagen")


# In[18]:


cars.company_name.unique()


# #### PLOTTING GRAPHS
# - Plotting Graphs for Price Using `Distribution plot` and `Boxplot`

# In[19]:


#giving size of graph
plt.figure(figsize=(20,8))

# plotting for car price distribution as 1st graph
plt.subplot(1,2,1)   
plt.title("Car Price Distribution Plot")
sns.histplot(cars.price, kde=True)


# plotting for car price boxplot as 2nd graph
plt.subplot(1,2,2)
plt.title("Car Price Spread")
sns.boxplot(cars.price)

plt.show()


# In[20]:


cars.company_name.value_counts()


# In[21]:


cars.fueltype.value_counts()


# In[22]:


#giving size of graph
plt.figure(figsize=(20,8))

# plotting for car price distribution as 1st graph
plt.subplot(1,3,1) 
plt1 = cars.company_name.value_counts().plot(kind="bar")
plt.title("Companies")
plt1.set(xlabel = "Car Company", ylabel = "Frequency of Company")


plt.subplot(1,3,2) 
plt1 = cars.fueltype.value_counts().plot(kind="bar")
plt.title("Fuel Type")
plt1.set(xlabel = "Fuel Type", ylabel = "Frequency of Fuel Type")

plt.subplot(1,3,3) 
plt1 = cars.carbody.value_counts().plot(kind="bar")
plt.title("Car Body Type")
plt1.set(xlabel = "Fuel Type", ylabel = "Frequency of Body Type")

plt.show()


# In[23]:


plt.figure(figsize=(20,8),edgecolor="#003f5c")

plt.subplot(1,2,1)
plt.title("Companies")
sns.countplot(cars.enginetype)

plt.subplot(1,2,2)
plt.title("Companies")
sns.boxplot(x = cars.enginetype, y= cars.price)

plt.tight_layout()
plt.show()


# In[24]:


pd.DataFrame(cars.groupby("company_name")["price"].mean().sort_values(ascending= False))


# In[25]:


plt.figure(figsize=(10,10))
df = pd.DataFrame(cars.groupby("company_name")["price"].mean().sort_values(ascending= False))
df.plot.bar()
plt.title("Company Price Average")


plt.show()


# In[26]:


def scatter(x, fig):
    plt.subplot(5,2, fig)
    plt.scatter(cars[x], cars["price"])
    plt.title(x+"vs Price")
    plt.ylabel("Price")
    plt.xlabel(x)

plt.figure(figsize=(20,20))

scatter("carlength",1)
scatter("carwidth",2)
scatter("carheight",3)
scatter("curbweight",4)

plt.tight_layout()


# In[27]:


def pair_plot(x,y,z):
    sns.pairplot(cars, x_vars=[x,y,z], y_vars="price", height=4)
    plt.show()

pair_plot("enginesize","boreratio","stroke")
pair_plot("horsepower",'peakrpm', "aspiration")
pair_plot("drivewheel","wheelbase","doornumber")

plt.tight_layout()


# In[28]:


cars[["citympg","highwaympg"]]


# - We want to give more importance to `city mileage` than `highway mileage.
# - Feature Engineering

# In[29]:


cars["fuel_economy"] = (0.70 * cars.citympg) + (0.30 * cars.highwaympg)
cars.head()


# In[30]:


cars.duplicated().sum()


# In[31]:


plt.figure(figsize=(10,4))

plt.subplot(1,2,1), 

plt.title("Car's HP vs Price")
sns.scatterplot(cars, x = cars.horsepower, y = cars.price, color="#059900")

plt.subplot(1,2,2)
plt.title("Car's fuel economy vs Price")
sns.scatterplot(cars, x = cars.fuel_economy, y = cars.price, color="#FF0000")

plt.tight_layout()
plt.show()


# In[32]:


cars["fuel_economy"].corr(cars["price"])


# In[33]:


cars.describe(include='all')


# In[34]:


cars.columns


# In[35]:


cars[["enginesize","stroke","boreratio"]].corr()


# In[36]:


plt.figure(figsize=(10,4))

sns.scatterplot(x = cars.enginesize, y = cars.stroke)
plt.title("Engine Size Corelation with Stroke")
plt.tight_layout()


plt.show()


# In[37]:


plt.figure(figsize=(10,4))

sns.scatterplot(x = cars.boreratio, y = cars.stroke)
plt.title("Bore ratio Corelation with Stroke")
plt.tight_layout()

plt.show()


# In[38]:


num_cols = cars[["price","fuel_economy",'horsepower']]
num_cols.describe()


# In[39]:


plt.figure(figsize=(4,4))
dw = cars.groupby("drivewheel")["price"].mean().sort_values(ascending= False)
dw.plot.bar()
plt.title("Drive Wheel")
plt.tight_layout()
plt.show()


# - Most Cars are `rwd` 

# In[40]:


plt.figure(figsize=(4,4))
asp = cars["aspiration"].value_counts()
asp.plot.bar()
plt.title("Car Aspiration Type")
plt.show()


# In[41]:


cars.info()


# In[42]:


plt.figure(figsize=(5,5))

sns.boxplot(cars.fuel_economy)
plt.title("Car Company")
plt.tight_layout()

plt.show()


# In[43]:


sns.regplot(x= cars.enginesize, y = cars.price)
plt.show()


# - COLLINEARITY
# - rescaling
# - z score
# - min/max score

# task: EDA FOR ML USED CAR PREDICTION MODEL

# - CHECK CO RELATION BETWEEN enginszine,boreratio and stroke
# - use scatter plot
# - do all kind of research for this data, do eda and whatever possible
# - make graphs, understand graphs, make doubts and clear doubts
