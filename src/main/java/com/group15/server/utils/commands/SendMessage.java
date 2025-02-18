package com.group15.server.utils.commands;

public interface SendMessage extends Command {
    void send(String recipient, String message);
}
