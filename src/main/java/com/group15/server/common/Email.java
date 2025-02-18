package com.group15.server.common;

/**
 * Definition of an email as a java object. We can later map these to json files
 */
public class Email {
    
    private Email prev; // Previous email for email chains
    private String timestamp;
    private String sender;
    private String subject;
    private String body;

    public Email(Email prev, String timestamp, String sender, String subject, String body){
        this.prev = prev;
        this.timestamp = timestamp;
        this.sender = sender;
        this.subject = subject;
        this.body = body;
    }

    public String timestamp(){
        return this.timestamp;
    }

    public String sender(){
        return this.sender;
    }

    public String subject(){
        return this.subject;
    }

    public String body(){
        return this.body;
    }

    @Override
    public String toString(){
        StringBuilder bob = new StringBuilder();
        if(prev != null){
            bob.append(prev.toString());
        }

        bob
            .append("Email - ")
            .append("Timestamp : " + timestamp + "; ")
            .append("Sender : " + this.sender + "; ")
            .append("Subject : " + this.subject + "; ")
            .append("Body : " + this.body + "; ");

        return bob.toString();
    }

}
