data.py

import numpy as np

from sklearn.model\_selection import train\_test\_split

from sklearn.preprocessing import StandardScaler





def create\_client\_data(num\_clients=3, samples\_per\_client=300):

&#x20;   np.random.seed(42)



&#x20;   clients = \[]



&#x20;   for client\_id in range(num\_clients):



&#x20;       heart\_rate = np.random.normal(75, 12, samples\_per\_client)

&#x20;       activity = np.random.normal(60, 20, samples\_per\_client)

&#x20;       sleep = np.random.normal(7, 1.2, samples\_per\_client)

&#x20;       temperature = np.random.normal(36.7, 0.4, samples\_per\_client)



&#x20;       # Simulated health-risk condition

&#x20;       risk\_score = (

&#x20;           (heart\_rate > 95).astype(int)

&#x20;           + (activity < 35).astype(int)

&#x20;           + (sleep < 5.5).astype(int)

&#x20;           + (temperature > 37.5).astype(int)

&#x20;       )



&#x20;       y = (risk\_score >= 2).astype(np.float32)



&#x20;       X = np.column\_stack(\[

&#x20;           heart\_rate,

&#x20;           activity,

&#x20;           sleep,

&#x20;           temperature

&#x20;       ]).astype(np.float32)



&#x20;       X\_train, X\_test, y\_train, y\_test = train\_test\_split(

&#x20;           X,

&#x20;           y,

&#x20;           test\_size=0.2,

&#x20;           random\_state=42,

&#x20;           stratify=y

&#x20;       )



&#x20;       scaler = StandardScaler()



&#x20;       X\_train = scaler.fit\_transform(X\_train).astype(np.float32)

&#x20;       X\_test = scaler.transform(X\_test).astype(np.float32)



&#x20;       clients.append({

&#x20;           "X\_train": X\_train,

&#x20;           "y\_train": y\_train,

&#x20;           "X\_test": X\_test,

&#x20;           "y\_test": y\_test

&#x20;       })



&#x20;   return clients



**model.py**

import tensorflow as tf





def create\_model():

&#x20;   model = tf.keras.Sequential(\[

&#x20;       tf.keras.layers.Input(shape=(4,)),



&#x20;       tf.keras.layers.Dense(

&#x20;           64,

&#x20;           activation="relu"

&#x20;       ),



&#x20;       tf.keras.layers.Dense(

&#x20;           32,

&#x20;           activation="relu"

&#x20;       ),



&#x20;       tf.keras.layers.Dense(

&#x20;           1,

&#x20;           activation="sigmoid"

&#x20;       )

&#x20;   ])



&#x20;   model.compile(

&#x20;       optimizer=tf.keras.optimizers.Adam(learning\_rate=0.001),

&#x20;       loss="binary\_crossentropy",

&#x20;       metrics=\["accuracy"]

&#x20;   )



&#x20;   return model





**client.py**



import flwr as fl

import tensorflow as tf



from model import create\_model

from data import create\_client\_data





CLIENT\_DATA = create\_client\_data(

&#x20;   num\_clients=3,

&#x20;   samples\_per\_client=300

)





class HealthClient(fl.client.NumPyClient):



&#x20;   def \_\_init\_\_(self, client\_id):

&#x20;       self.client\_id = client\_id



&#x20;       self.model = create\_model()



&#x20;       data = CLIENT\_DATA\[client\_id]



&#x20;       self.X\_train = data\["X\_train"]

&#x20;       self.y\_train = data\["y\_train"]



&#x20;       self.X\_test = data\["X\_test"]

&#x20;       self.y\_test = data\["y\_test"]



&#x20;   def get\_parameters(self, config):

&#x20;       return self.model.get\_weights()



&#x20;   def fit(self, parameters, config):



&#x20;       print(

&#x20;           f"\\nClient {self.client\_id + 1}: "

&#x20;           f"training locally..."

&#x20;       )



&#x20;       self.model.set\_weights(parameters)



&#x20;       history = self.model.fit(

&#x20;           self.X\_train,

&#x20;           self.y\_train,

&#x20;           epochs=2,

&#x20;           batch\_size=32,

&#x20;           verbose=0

&#x20;       )



&#x20;       accuracy = history.history\["accuracy"]\[-1]

&#x20;       loss = history.history\["loss"]\[-1]



&#x20;       print(

&#x20;           f"Client {self.client\_id + 1} "

&#x20;           f"Loss={loss:.4f}, "

&#x20;           f"Accuracy={accuracy:.4f}"

&#x20;       )



&#x20;       return (

&#x20;           self.model.get\_weights(),

&#x20;           len(self.X\_train),

&#x20;           {

&#x20;               "accuracy": float(accuracy),

&#x20;               "loss": float(loss)

&#x20;           }

&#x20;       )



&#x20;   def evaluate(self, parameters, config):



&#x20;       self.model.set\_weights(parameters)



&#x20;       loss, accuracy = self.model.evaluate(

&#x20;           self.X\_test,

&#x20;           self.y\_test,

&#x20;           verbose=0

&#x20;       )



&#x20;       return (

&#x20;           float(loss),

&#x20;           len(self.X\_test),

&#x20;           {

&#x20;               "accuracy": float(accuracy)

&#x20;           }

&#x20;       )





def client\_fn(cid):



&#x20;   return HealthClient(

&#x20;       int(cid)

&#x20;   ).to\_client()





app = fl.client.ClientApp(

&#x20;   client\_fn=client\_fn

)





**server.py**



import flwr as fl



from flwr.server import ServerConfig

from flwr.server.strategy import FedAvg





def server\_fn(context):



&#x20;   strategy = FedAvg(

&#x20;       fraction\_fit=1.0,

&#x20;       fraction\_evaluate=1.0,

&#x20;       min\_fit\_clients=3,

&#x20;       min\_evaluate\_clients=3,

&#x20;       min\_available\_clients=3,

&#x20;   )



&#x20;   config = ServerConfig(

&#x20;       num\_rounds=5

&#x20;   )



&#x20;   return fl.server.ServerAppComponents(

&#x20;       strategy=strategy,

&#x20;       config=config

&#x20;   )





app = fl.server.ServerApp(

&#x20;   server\_fn=server\_fn

)





**pyproject.toml**





\[project]

name = "federated-health-monitoring"

version = "1.0.0"

description = "Federated Learning Based Personalized Health Monitoring System"

requires-python = ">=3.10"



dependencies = \[

&#x20;   "flwr\[simulation]>=1.20.0",

&#x20;   "tensorflow>=2.15",

&#x20;   "numpy",

&#x20;   "pandas",

&#x20;   "scikit-learn",

&#x20;   "matplotlib"

]



\[tool.flwr.app]

publisher = "student"



\[tool.flwr.app.components]

serverapp = "server:app"

clientapp = "client:app"



\[tool.flwr.federations]

default = "local-simulation"



\[tool.flwr.federations.local-simulation]

options.num-supernodes = 3

