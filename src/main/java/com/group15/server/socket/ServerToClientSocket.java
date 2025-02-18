package com.group15.server.socket;

import java.io.IOException;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

import com.auth0.jwt.JWT;
import com.auth0.jwt.algorithms.Algorithm;
import com.auth0.jwt.exceptions.JWTVerificationException;
import com.group15.server.operations.OperationManager;
import com.group15.server.operations.common.types.AbstractSharedAccessOperation;
import com.group15.server.utils.JWTSecretKey;
import com.group15.server.utils.logger.Log;

import jakarta.websocket.CloseReason;
import jakarta.websocket.OnClose;
import jakarta.websocket.OnMessage;
import jakarta.websocket.OnOpen;
import jakarta.websocket.Session;
import jakarta.websocket.server.PathParam;
import jakarta.websocket.server.ServerEndpoint;

@ServerEndpoint("/ws/{token}")
public class ServerToClientSocket {
    static private final Map<String, Session> userSessions = new ConcurrentHashMap<>();
    static private final String JWT_SECRET_KEY = JWTSecretKey.get();

    private Session session;

    @OnOpen
    public void onOpen(Session session, @PathParam("token") String token) throws IOException {
        Log.info("Opening new websocket connection...");
        this.session = session;

        String username = getUsernameFromToken(token);

        if (username == null) {
            session.close(new CloseReason(CloseReason.CloseCodes.CANNOT_ACCEPT, "Invalid token"));
            return;
        }

        userSessions.put(username, session);
        Log.info(username + " connected via WebSocket.");
        session.getBasicRemote().sendText("{\"message\": \"Connection secured!\"}");
    }

    @OnMessage
    public void onMessage(Session session, String message) {
        Log.info("Received message : " + message + " from Session : " + this.session.getId());
        OperationManager.submitOperation(session.getId(), new AbstractSharedAccessOperation<Boolean>() {


            @Override
            public void cleanClose() {
                // TODO Auto-generated method stub
                throw new UnsupportedOperationException("Unimplemented method 'cleanClose'");
            }

            @Override
            protected Boolean callHook() {
                Log.debug("Called send message operation");
                return true;
            }

        });
    }

    @OnClose
    public void onClose(Session session, CloseReason reason) {
        userSessions.values().remove(session);
        Log.info("Client disconnected: " + reason);
    }

    public static void sendMessageToUser(String username, String message) throws IOException {
        Session session = userSessions.get(username);
        OperationManager.submitOperation(session.getId(), new AbstractSharedAccessOperation<Boolean>() {

            @Override
            public void cleanClose() {
                // TODO Auto-generated method stub
                throw new UnsupportedOperationException("Unimplemented method 'cleanClose'");
            }

            @Override
            protected Boolean callHook() {
                Log.debug("Called send message operation");
                return true;
            }
            
        });
        if (session != null && session.isOpen()) {
            try {
                session.getBasicRemote().sendText(message);
            } catch (IOException e) {
                Log.error("IO exception when trying to send message to user : " + e.getMessage());
            }
        }
    }

    private String getUsernameFromToken(String token) {
        try {
            return JWT.require(Algorithm.HMAC256(JWT_SECRET_KEY)).build().verify(token).getSubject();
        } catch (JWTVerificationException e) {
            return null;
        }
    }

}
