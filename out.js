import {ChatCohere,CohereEmbeddings} from "@langchain/cohere";
import dotenv from "dotenv/config";
import { Pinecone } from "@pinecone-database/pinecone";
import { HumanMessage,ToolMessage,AIMessage } from "langchain";

const userInput = "What is the main theme of the story?";

const embeddings = new CohereEmbeddings({
    model: "embed-v5.0-fast",
    apiKey: process.env.COHERE_API_KEY
});

const vector = await embeddings.embedQuery(userInput)


const pc = new Pinecone({ apiKey: process.env.PINECONE_API_KEY });

const index = pc.Index({
    name: "rag",
            host: "https://rag-uumdypn.svc.aped-4627-b74a.pinecone.io"
}); 


const results=await index.documents.search({
    topK:5,
    scoreBy:[
      {  type:'dense_vector',
        fields:['embedding'],
        values:vector,
    }
    ],
    includeFields:['content']
});
 

const model = new ChatCohere({
    model: "command-a-03-2025",
    apiKey: process.env.COHERE_API_KEY
});

const response = await model.invoke(userInput);

console.log(results)  

const messages = []

messages.push(new HumanMessage(userInput));
messages.push(new ToolMessage({content: JSON.stringify(results)}));

const aiResponse = await model.invoke(messages);

console.log("AI Response:", aiResponse);